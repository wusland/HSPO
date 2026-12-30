"""Hallucination-Grounded-Marks and area-weighted scoring with Qwen."""

import argparse
import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.grid_overlay import draw_grid_and_labels
from scripts.rle_utils import from_cells

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
TYPES = ["物体变化", "结构篡改", "文字扭曲", "纹理畸变"]


def schema(**fields):
    return dict(
        type="object",
        additionalProperties=False,
        required=list(fields),
        properties=fields,
    )


STRING = {"type": "string"}
REGION = schema(
    object=STRING,
    hallucination_type=dict(type="string", enum=TYPES),
    description=STRING,
    grid_numbers=dict(
        type="array",
        minItems=1,
        maxItems=256,
        items=dict(type="integer", minimum=1, maximum=256),
    ),
)
DETECTION = schema(
    gt_description=STRING,
    has_hallucination=dict(type="boolean"),
    hallucinations=dict(type="array", items=REGION),
)
REVIEW = schema(score=dict(type="number", minimum=0, maximum=1), rationale=STRING)


def encode_image_to_base64(image, quality: int = 75) -> str:
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def load_image(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


class GridHALClient:
    def __init__(self, url, model, seed=None):
        import httpx
        from openai import OpenAI

        timeout = httpx.Timeout(300, connect=30)
        self.client = OpenAI(
            api_key="EMPTY",
            base_url=url,
            timeout=timeout,
            max_retries=0,
            http_client=httpx.Client(timeout=timeout, trust_env=False),
        )
        self.model = model
        self.grid_rows = self.grid_cols = 16
        self.max_tokens_detect = 2400
        self.max_tokens_refine = 4096
        self._api_kwargs = dict(extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        if seed is not None:
            self._api_kwargs["seed"] = seed

    def _call_vlm(self, messages, max_tokens, schema, temperature=0.1):
        api_kwargs = dict(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        api_kwargs.update(self._api_kwargs)
        api_kwargs["response_format"] = dict(
            type="json_schema",
            json_schema=dict(name="hgm_response", strict=True, schema=schema),
        )
        response = self.client.chat.completions.create(**api_kwargs)
        choice = response.choices[0]
        content = choice.message.content
        finish_reason = choice.finish_reason
        if finish_reason != "stop" or not content:
            raise ValueError(f"Incomplete Qwen response ({finish_reason})")
        return json.loads(content)

    def detect(self, gt_path, sr_path):
        prompt = (PROMPTS / "detect.txt").read_text()
        gt_img = load_image(gt_path)
        sr_img = load_image(sr_path)
        if gt_img.shape != sr_img.shape or min(gt_img.shape[:2]) < 16:
            raise ValueError("Expected aligned images at least 16x16")
        # Resize before drawing the grid so the labels stay sharp.
        h, w = gt_img.shape[:2]
        min_side = min(h, w)
        if min_side < 1024:
            scale = 1024.0 / min_side
            new_h, new_w = int(h * scale), int(w * scale)
            gt_img = cv2.resize(gt_img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            sr_img = cv2.resize(sr_img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        sr_grid_img_actual = draw_grid_and_labels(
            sr_img, rows=self.grid_rows, cols=self.grid_cols
        )
        b64_gt = encode_image_to_base64(gt_img)
        b64_sr = encode_image_to_base64(sr_img)
        b64_sr_grid = encode_image_to_base64(sr_grid_img_actual)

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
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64_sr_grid}"},
                    },
                ],
            }
        ]
        result = self._call_vlm(messages, self.max_tokens_detect, DETECTION)
        regions = result["hallucinations"]
        if not isinstance(regions, list) or result["has_hallucination"] is not bool(regions):
            raise ValueError("Inconsistent candidate list")
        for region in regions:
            region["grid_numbers"] = validate(region)
        return result


def validate(region):
    cells = region["grid_numbers"]
    if (
        not isinstance(cells, list)
        or not cells
        or any(type(i) is not int or not 1 <= i <= 256 for i in cells)
    ):
        raise ValueError("Expected grid numbers in 1..256")
    if region["hallucination_type"] not in TYPES:
        raise ValueError("Unknown category")
    return sorted(set(cells))


def main():
    """Save single-pass training detections in the LSDIR region format."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    for arg in ("gt", "sr", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18371/v1")
    parser.add_argument("--model", default="Qwen/Qwen3.6-27B")
    parser.add_argument("--seed", type=int, help="Optional vLLM sampling seed")
    args = parser.parse_args()
    with Image.open(args.sr) as image:
        size = (image.height, image.width)
    if any(n % 16 for n in size):
        parser.error("Training dimensions must be divisible by 16")
    client = GridHALClient(args.url, args.model, seed=args.seed)
    try:
        result = client.detect(args.gt, args.sr)
    finally:
        client.client.close()
    regions = []
    for h in result["hallucinations"]:
        regions.append(
            dict(
                mask=from_cells(h["grid_numbers"], (16, 16), size),
                type=h["hallucination_type"],
                obj=h["object"],
                desc=h["description"],
            )
        )
    record = dict(size=size, regions=regions, n=len(regions))
    if args.seed is not None:
        record["seed"] = args.seed
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "detect.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
