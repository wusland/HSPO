"""Shared image handling and FLUX model setup for both inference scripts."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.color_fix import adain_color_fix
from src.config.dpo_config import DPOConfig
from src.models import load_models

DEFAULT_SEED = 42


def load_image(path):
    pil = Image.open(path).convert("RGB")
    return pil


def tensor_from_pil(pil):
    """Convert a PIL image to a float32 tensor in [0, 1] with channels first."""
    return torch.from_numpy(np.array(pil).astype(np.float32) / 255.0).permute(2, 0, 1)


def inference_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--pretrained_model_path", default=DPOConfig.pretrained_model_path)
    parser.add_argument("--controlnet_path", default=DPOConfig.controlnet_path)
    for arg in ("lr", "sr"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="Sampling seed (default: 42)"
    )
    return parser


def prepare_inference(args):
    lr = load_image(args.lr)
    w, h = [d * args.scale for d in lr.size]
    if min(w, h, args.steps) <= 0 or w % 16 or h % 16:
        raise ValueError("Use positive steps and output dimensions divisible by 16.")
    lr_resized = lr.resize((w, h), Image.Resampling.LANCZOS)
    lr_tensor = tensor_from_pil(lr_resized)
    config = DPOConfig(
        pretrained_model_path=args.pretrained_model_path, controlnet_path=args.controlnet_path
    )
    device = torch.device("cuda")
    weight_dtype = torch.bfloat16
    models = load_models(config)
    models.update(device=device, weight_dtype=weight_dtype)
    models["vae"].to(device, dtype=torch.float32).eval()
    for name in ("controlnet", "transformer"):
        models[name].requires_grad_(False).to(device, dtype=weight_dtype).eval()
    return models, lr_resized, lr_tensor


def save_sr(sr, lr_resized, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    sr = sr.detach().float().cpu()
    sr_np = (sr.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    adain_color_fix(Image.fromarray(sr_np), lr_resized).save(output)
