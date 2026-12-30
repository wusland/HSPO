"""Hallucination-Grounded-Marks and area-weighted scoring with Qwen."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.grid_overlay import get_grid_cell_size
from scripts.pipeline import (
    PROMPTS,
    REVIEW,
    GridHALClient,
    encode_image_to_base64,
    load_image,
    validate,
)

_PADDING = 30
_MAX_SIDE = 512


def crop_with_padding(
    img: np.ndarray,
    bbox_xyxy: tuple,
    padding: int = _PADDING,
    max_side: int = _MAX_SIDE,
) -> np.ndarray:
    """Pad the bounding box, clip it to the image, and cap the longer side."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = bbox_xyxy
    x0 = max(0, x0 - padding)
    y0 = max(0, y0 - padding)
    x1 = min(w, x1 + padding)
    y1 = min(h, y1 + padding)
    crop = img[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if max(ch, cw) > max_side:
        scale = max_side / max(ch, cw)
        crop = cv2.resize(
            crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_LANCZOS4
        )
    return crop


def call_scorer(
    client: GridHALClient,
    prompt: str,
    gt_crop: np.ndarray,
    sr_crop: np.ndarray,
) -> dict:
    b64_gt = encode_image_to_base64(gt_crop)
    b64_sr = encode_image_to_base64(sr_crop)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_gt}"},
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_sr}"},
                },
            ],
        }
    ]
    return client._call_vlm(messages, client.max_tokens_refine, REVIEW)


def box(cell, size):
    y, x = divmod(cell - 1, 16)
    w, h = size
    ch, cw = get_grid_cell_size(h, w)
    return min(x * cw, w), min(y * ch, h), min((x + 1) * cw, w), min((y + 1) * ch, h)


def compute_ahs(size, regions):
    ahs = 0.0
    for region in regions:
        score = region["score"]
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError("Invalid score")
        for cell in validate(region):
            x, y, r, b = box(cell, size)
            ahs += score * (r - x) * (b - y) / (size[0] * size[1])
    return ahs


def detect(gt_path, sr_path, client):
    gt, sr = load_image(gt_path), load_image(sr_path)
    h, w = gt.shape[:2]
    result = client.detect(gt_path, sr_path)
    regions = result["hallucinations"]
    verify = (PROMPTS / "verify.txt").read_text()
    for region in regions:
        cells = region["grid_numbers"]
        x, y, r, b = zip(*(box(i, (w, h)) for i in cells))
        bbox = (min(x), min(y), max(r), max(b))
        crop = (
            max(0, bbox[0] - _PADDING),
            max(0, bbox[1] - _PADDING),
            min(w, bbox[2] + _PADDING),
            min(h, bbox[3] + _PADDING),
        )
        answer = call_scorer(
            client,
            verify,
            crop_with_padding(gt, bbox),
            crop_with_padding(sr, bbox),
        )
        region.update(crop=crop, score=answer["score"], rationale=answer["rationale"])
    ahs = compute_ahs((w, h), regions)
    return dict(size=(w, h), gt_description=result["gt_description"], regions=regions, ahs=ahs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gt", type=Path)
    p.add_argument("sr", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model", default="Qwen/Qwen3.6-27B")
    p.add_argument("--url", default="http://127.0.0.1:18371/v1")
    p.add_argument("--seed", type=int, help="Optional vLLM sampling seed")
    args = p.parse_args()

    client = GridHALClient(args.url, args.model, seed=args.seed)
    try:
        report = detect(args.gt, args.sr, client)
    finally:
        client.client.close()
    if args.seed is not None:
        report["seed"] = args.seed
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("AHS", report["ahs"])


if __name__ == "__main__":
    main()
