"""FLUX component loading shared by training and inference."""

import logging
import os

from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxTransformer2DModel,
)
from diffusers.models.controlnets.controlnet_flux import FluxControlNetModel
from safetensors.torch import load_file
from transformers import AutoTokenizer, CLIPTextModel, T5EncoderModel

logger = logging.getLogger(__name__)


def load_models(config):
    """Cache empty prompt embeddings before loading the FLUX transformer."""
    import torch

    path = config.pretrained_model_path

    logger.info("Loading tokenizers...")
    tokenizer = AutoTokenizer.from_pretrained(path, subfolder="tokenizer")
    tokenizer_2 = AutoTokenizer.from_pretrained(path, subfolder="tokenizer_2")

    logger.info("Loading text encoders...")
    text_encoder = CLIPTextModel.from_pretrained(
        path, subfolder="text_encoder", dtype=torch.bfloat16
    )
    text_encoder_2 = T5EncoderModel.from_pretrained(
        path, subfolder="text_encoder_2", dtype=torch.bfloat16
    )

    device = torch.device(f"cuda:{os.environ.get('LOCAL_RANK', '0')}")
    weight_dtype = (
        torch.bfloat16
        if config.mixed_precision == "bf16"
        else torch.float16
        if config.mixed_precision == "fp16"
        else torch.float32
    )

    text_encoder = text_encoder.to(device, dtype=weight_dtype)
    text_encoder_2 = text_encoder_2.to(device, dtype=weight_dtype)

    logger.info("Precomputing empty text embeddings (T5-XXL) before loading Transformer...")
    with torch.no_grad():
        text_inputs = tokenizer_2(
            [""],
            padding="max_length",
            max_length=512,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        empty_prompt_embeds = text_encoder_2(text_inputs.input_ids)[0]
        empty_prompt_embeds = empty_prompt_embeds.to(dtype=weight_dtype)
        clip_inputs = tokenizer(
            [""],
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        pooled = text_encoder(clip_inputs.input_ids)
        if hasattr(pooled, "pooler_output"):
            empty_pooled_embeds = pooled.pooler_output
        else:
            empty_pooled_embeds = pooled[0][:, 0, :]
        empty_pooled_embeds = empty_pooled_embeds.to(dtype=weight_dtype)

    # Free GPU memory for the transformer and ControlNet.
    text_encoder_2 = text_encoder_2.to("cpu")
    text_encoder = text_encoder.to("cpu")
    del text_inputs, clip_inputs, pooled
    torch.cuda.empty_cache()
    logger.info(
        f"T5-XXL offloaded to CPU. GPU mem after precompute: {torch.cuda.memory_allocated() / 1024**3:.1f} GB"
    )

    logger.info("Loading VAE...")
    vae = AutoencoderKL.from_pretrained(path, subfolder="vae")

    logger.info("Loading Transformer...")

    transformer = FluxTransformer2DModel.from_pretrained(
        path, subfolder="transformer", torch_dtype=weight_dtype
    )
    logger.info("Loading policy ControlNet...")

    def load_controlnet(checkpoint_path):
        model = FluxControlNetModel(
            in_channels=64,  # packed VAE latents: 16 channels * 2x2 patch = 64
            attention_head_dim=transformer.config["attention_head_dim"],
            num_attention_heads=transformer.config["num_attention_heads"],
            num_layers=config.num_double_layers,
            num_single_layers=config.num_single_layers,
            pooled_projection_dim=transformer.config.get("pooled_projection_dim", 768),
            joint_attention_dim=transformer.config.get("joint_attention_dim", 4096),
            guidance_embeds=transformer.config.get("guidance_embeds", True),
        )
        state = load_file(checkpoint_path)
        incompatible = model.load_state_dict(state, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                f"ControlNet checkpoint mismatch for {checkpoint_path}: "
                f"missing={incompatible.missing_keys[:5]}, "
                f"unexpected={incompatible.unexpected_keys[:5]}"
            )
        return model

    controlnet = load_controlnet(config.controlnet_path)
    logger.info("Policy ControlNet loaded from %s", config.controlnet_path)
    logger.info("Loading scheduler...")
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(path, subfolder="scheduler")

    return {
        "vae": vae,
        "transformer": transformer,
        "controlnet": controlnet,
        "noise_scheduler": noise_scheduler,
        "empty_prompt_embeds": empty_prompt_embeds.to("cpu"),
        "empty_pooled_embeds": empty_pooled_embeds.to("cpu"),
    }
