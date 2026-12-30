"""Single-image C-FLUX super-resolution with two PEFT adapters."""

from pathlib import Path

import numpy as np
import torch
from diffusers.pipelines.flux.pipeline_flux import calculate_shift, retrieve_timesteps
from peft import PeftModel

from src.config.dpo_config import DPOConfig
from src.inference import DEFAULT_SEED, inference_parser, prepare_inference, save_sr


def pack_latents(latents):
    """[B, C, H, W] → [B, (H//2)*(W//2), C*4]"""
    B, C, H, W = latents.shape
    return (
        latents.view(B, C, H // 2, 2, W // 2, 2)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(B, (H // 2) * (W // 2), C * 4)
    )


def unpack_latents(packed, height, width):
    """[B, seq, C*4] → [B, C, H, W]"""
    B, seq, ch = packed.shape
    H2, W2 = height // 2, width // 2
    return (
        packed.view(B, H2, W2, ch // 4, 2, 2)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(B, ch // (2 * 2), height, width)
    )


@torch.no_grad()
def generate_sr(
    models,
    lr_tensor,
    output_h,
    output_w,
    guidance_scale=2.5,
    num_inference_steps=25,
    seed=DEFAULT_SEED,
):
    device = models["device"]
    weight_dtype = models["weight_dtype"]
    vae = models["vae"]
    transformer = models["transformer"]
    controlnet = models["controlnet"]
    noise_scheduler = models["noise_scheduler"]
    prompt_embeds = models["empty_prompt_embeds"].to(device, dtype=weight_dtype)
    pooled_embeds = models["empty_pooled_embeds"].to(device, dtype=weight_dtype)
    H_img, W_img = output_h, output_w
    H_lat, W_lat = H_img // 8, W_img // 8
    packed_h, packed_w = H_lat // 2, W_lat // 2
    seq_len = packed_h * packed_w
    num_channels_latents = transformer.config.in_channels // 4

    latent_ids = torch.zeros(packed_h, packed_w, 3, device=device, dtype=weight_dtype)
    latent_ids[..., 1] += torch.arange(packed_h, device=device)[:, None]
    latent_ids[..., 2] += torch.arange(packed_w, device=device)[None, :]
    latent_ids = latent_ids.reshape(-1, 3)

    text_ids = torch.zeros(512, 3, device=device, dtype=weight_dtype)

    sigmas = np.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps)
    mu = calculate_shift(
        seq_len,
        noise_scheduler.config.get("base_image_seq_len", 256),
        noise_scheduler.config.get("max_image_seq_len", 4096),
        noise_scheduler.config.get("base_shift", 0.5),
        noise_scheduler.config.get("max_shift", 1.15),
    )
    timesteps, _ = retrieve_timesteps(
        noise_scheduler, num_inference_steps, device, sigmas=sigmas, mu=mu
    )

    B = 1
    prompt_embeds = prompt_embeds.repeat(B, 1, 1) if prompt_embeds.dim() == 3 else prompt_embeds
    pooled_embeds = pooled_embeds.repeat(B, 1) if pooled_embeds.dim() == 2 else pooled_embeds

    generator = torch.Generator(device=device).manual_seed(seed)

    # VAE sampling and initial noise share the seeded generator.
    lr_vae = lr_tensor.unsqueeze(0).to(device=device, dtype=weight_dtype)
    lr_vae_input = lr_vae.to(dtype=torch.float32) * 2.0 - 1.0
    lr_latents = vae.encode(lr_vae_input).latent_dist.sample(generator=generator)
    lr_latents = (lr_latents - vae.config.shift_factor) * vae.config.scaling_factor
    control_image = pack_latents(lr_latents.to(dtype=weight_dtype))

    latents_4d = torch.randn(
        B,
        num_channels_latents,
        H_lat,
        W_lat,
        device=device,
        dtype=weight_dtype,
        generator=generator,
    )
    latents = pack_latents(latents_4d)
    guidance = torch.full((B,), guidance_scale, device=device, dtype=weight_dtype)

    for i, t in enumerate(timesteps):
        timestep = t.expand(B).to(dtype=weight_dtype)
        with torch.amp.autocast(device.type, enabled=device.type == "cuda", dtype=weight_dtype):
            cn_block, cn_single = controlnet(
                hidden_states=latents,
                controlnet_cond=control_image,
                conditioning_scale=1.0,
                timestep=timestep / 1000,
                guidance=guidance,
                pooled_projections=pooled_embeds,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=latent_ids,
                return_dict=False,
            )

        with torch.amp.autocast(device.type, enabled=device.type == "cuda", dtype=weight_dtype):
            noise_pred = transformer(
                hidden_states=latents,
                timestep=timestep / 1000,
                guidance=guidance,
                pooled_projections=pooled_embeds,
                encoder_hidden_states=prompt_embeds,
                controlnet_block_samples=cn_block,
                controlnet_single_block_samples=cn_single,
                txt_ids=text_ids,
                img_ids=latent_ids,
                return_dict=False,
            )[0]

        dt = noise_scheduler.sigmas[i + 1] - noise_scheduler.sigmas[i]
        latents = latents + dt * noise_pred

    latents_4d = unpack_latents(latents, H_lat, W_lat)
    latents_4d = (latents_4d / vae.config.scaling_factor) + vae.config.shift_factor
    decoded = vae.decode(latents_4d.to(dtype=torch.float32), return_dict=False)[0]
    sr_01 = ((decoded.float().clamp(-1, 1) + 1.0) / 2.0).squeeze(0).cpu()

    return sr_01


def main():
    parser = inference_parser(__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    models, lr_resized, lr_tensor = prepare_inference(args)
    for name in ("controlnet", "transformer"):
        models[name] = (
            PeftModel.from_pretrained(
                models[name], str(args.checkpoint / (name + "_lora")), adapter_name="default"
            )
            .to(models["device"], dtype=models["weight_dtype"])
            .eval()
        )
    w, h = lr_resized.size
    sr = generate_sr(
        models, lr_tensor, h, w, DPOConfig.guidance_scale, args.steps, seed=args.seed
    )
    save_sr(sr, lr_resized, args.sr)


if __name__ == "__main__":
    main()
