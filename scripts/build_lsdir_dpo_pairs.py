"""Build flat LSDIR preference pairs from four single-pass detections."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from scripts import rle_utils

METHODS = ["sr_light", "sr_light_1", "sr_light_2", "sr_light_3"]
PAIRS = tuple(combinations(range(len(METHODS)), 2))
FEATHER_RADIUS = 10


def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def decode_regions_to_mask(detect: dict) -> np.ndarray:
    """Combine all detected regions into one binary mask."""
    regions = detect["regions"]
    H, W = detect["size"]
    if not regions:
        return np.zeros((H, W), dtype=bool)
    mask = np.zeros((H, W), dtype=bool)
    for region in regions:
        mask |= rle_utils.decode(region["mask"])
    return mask


def compute_psnr(sr: np.ndarray, gt: np.ndarray) -> float:
    diff = sr.astype(np.float32) - gt.astype(np.float32)
    mse = (diff**2).mean()
    if mse == 0:
        return 100.0
    return float(20 * np.log10(255.0 / np.sqrt(mse)))


def compose_chosen(
    sr_a: np.ndarray,
    sr_b: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    gt_image: np.ndarray,
    psnr_a: float,
    psnr_b: float,
    feather_radius: int = FEATHER_RADIUS,
) -> tuple[np.ndarray, float]:
    """Prefer the clean source, falling back to GT for joint failures."""
    H, W = mask_a.shape
    m_a = mask_a.astype(bool)
    m_b = mask_b.astype(bool)

    hal_union = m_a | m_b
    hal_both = m_a & m_b
    # Use the higher-PSNR image wherever both candidates are clean.
    src_idx = np.full((H, W), 0 if psnr_a >= psnr_b else 1, dtype=np.int8)

    src_idx = np.where(hal_union & (~m_a) & m_b, 0, src_idx)
    src_idx = np.where(hal_union & m_a & (~m_b), 1, src_idx)
    src_idx = np.where(hal_both, 2, src_idx)

    gt_fallback_mask = src_idx == 2
    gt_fallback_pct = float(gt_fallback_mask.mean())

    # Source indices 0, 1, and 2 select A, B, and GT.
    all_sources = [sr_a.astype(np.float32), sr_b.astype(np.float32)]
    all_sources.append(gt_image.astype(np.float32))
    stack = np.stack(all_sources)
    chosen_raw = np.zeros((H, W, 3), dtype=np.float32)
    for c in range(3):
        chosen_raw[:, :, c] = np.take_along_axis(stack[:, :, :, c], src_idx[None], axis=0)[0]

    # Feather only the GT fallback boundary.
    safe = 1.0 - gt_fallback_mask.astype(np.float32)
    safe_blur = gaussian_filter(safe, sigma=feather_radius)
    gt_f = gt_image.astype(np.float32)
    chosen = safe_blur[:, :, None] * chosen_raw + (1.0 - safe_blur[:, :, None]) * gt_f

    chosen = np.clip(chosen, 0, 255).astype(np.uint8)
    return chosen, gt_fallback_pct


def compose_rejected(
    sr_a: np.ndarray,
    sr_b: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    psnr_a: float,
    psnr_b: float,
) -> np.ndarray:
    H, W = mask_a.shape
    m_a = mask_a.astype(bool)
    m_b = mask_b.astype(bool)

    hal_union = m_a | m_b
    # When both candidates have the same detection status, reject the lower-PSNR one.
    use_a = np.full((H, W), psnr_a < psnr_b, dtype=bool)

    use_a = np.where(hal_union & m_a & (~m_b), True, use_a)
    use_a = np.where(hal_union & (~m_a) & m_b, False, use_a)

    rejected = np.where(use_a[:, :, None], sr_a, sr_b).astype(np.uint8)
    return rejected


def build_pair_for_sample(gt, sr_a, sr_b, mask_a, mask_b):
    psnr_a = compute_psnr(sr_a, gt)
    psnr_b = compute_psnr(sr_b, gt)
    chosen, gt_fraction = compose_chosen(sr_a, sr_b, mask_a, mask_b, gt, psnr_a, psnr_b)
    rejected = compose_rejected(sr_a, sr_b, mask_a, mask_b, psnr_a, psnr_b)
    combined_hal = np.logical_or(mask_a, mask_b).astype(np.float32)
    weight_mask = gaussian_filter(combined_hal, sigma=FEATHER_RADIUS)
    info = dict(
        psnr_a=round(psnr_a, 4),
        psnr_b=round(psnr_b, 4),
        gt_fallback_pct=round(gt_fraction * 100, 2),
        feather_radius=FEATHER_RADIUS,
        a_area_ratio=round(float(mask_a.mean()), 4),
        b_area_ratio=round(float(mask_b.mean()), 4),
    )
    return chosen, rejected, weight_mask, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("gt", "lr", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--sr", nargs=4, type=Path, required=True)
    p.add_argument("--reports", nargs=4, type=Path, required=True)
    p.add_argument("--name", required=True)
    args = p.parse_args()
    gt, lr = rgb(args.gt), rgb(args.lr)
    if gt.width != gt.height or gt.width % 16 or lr.width != lr.height:
        p.error("Expected square LR and GT with GT side divisible by 16")
    if not args.name or Path(args.name).name != args.name:
        p.error("Invalid sample name")
    images, masks = [], []
    for path, folder in zip(args.sr, args.reports):
        im = rgb(path)
        record = json.loads((folder / "detect.json").read_text())
        if im.size != gt.size or record["size"] != [gt.height, gt.width]:
            p.error(f"Size mismatch for {path}")
        images.append(np.asarray(im))
        masks.append(decode_regions_to_mask(record))
    lr = lr.resize((gt.width // 4, gt.height // 4), Image.Resampling.BICUBIC)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "pairs.jsonl"
    manifest_path.touch(exist_ok=True)
    for a, b in PAIRS:
        if not masks[a].any() and not masks[b].any():
            continue
        stem = f"{METHODS[a]}_vs_{METHODS[b]}__{args.name}"
        chosen, rejected, weight_mask, info = build_pair_for_sample(
            np.asarray(gt), images[a], images[b], masks[a], masks[b]
        )
        mask = Image.fromarray((weight_mask * 255).astype(np.uint8))
        if mask.getbbox() is None:
            continue
        outputs = dict(
            gt=gt,
            lr=lr,
            preferred=Image.fromarray(chosen),
            dispreferred=Image.fromarray(rejected),
            mask=mask,
        )
        meta = args.out / "metadata" / (stem + ".json")
        if meta.exists() or any((args.out / k / (stem + ".png")).exists() for k in outputs):
            p.error(f"Pair already exists: {stem}")
        record = {}
        for folder, image in outputs.items():
            path = args.out / folder / (stem + ".png")
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path)
            record[folder] = path.relative_to(args.out).as_posix()
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(
            json.dumps(
                dict(info, method_a=METHODS[a], method_b=METHODS[b], sample_name=args.name),
                indent=2,
            )
        )
        with manifest_path.open("a", encoding="utf-8") as manifest:
            manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(stem)


if __name__ == "__main__":
    main()
