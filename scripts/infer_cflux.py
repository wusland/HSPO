"""Super-resolve one image using the base FLUX ControlNet pipeline."""

import torch
from diffusers import FluxControlNetPipeline

from src.config.dpo_config import DPOConfig
from src.inference import DEFAULT_SEED, inference_parser, prepare_inference, save_sr


@torch.no_grad()
def run_inference(models, lr_tensor, num_inference_steps=25, seed=DEFAULT_SEED):
    device = models["device"]
    dtype = models["weight_dtype"]
    # load_models already encoded the empty prompt and released the text encoders.
    pipeline = FluxControlNetPipeline(
        scheduler=models["noise_scheduler"],
        vae=models["vae"],
        text_encoder=None,
        tokenizer=None,
        text_encoder_2=None,
        tokenizer_2=None,
        transformer=models["transformer"],
        controlnet=models["controlnet"],
    )
    img_tensor = (lr_tensor * 2 - 1).unsqueeze(0)
    generator = torch.Generator(device=device).manual_seed(seed)
    with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
        result = pipeline(
            prompt_embeds=models["empty_prompt_embeds"].to(device, dtype=dtype),
            pooled_prompt_embeds=models["empty_pooled_embeds"].to(device, dtype=dtype),
            control_image=img_tensor,
            num_inference_steps=num_inference_steps,
            controlnet_conditioning_scale=1.0,
            guidance_scale=DPOConfig.guidance_scale,
            generator=generator,
            height=lr_tensor.shape[-2],
            width=lr_tensor.shape[-1],
            output_type="pt",
        ).images[0]
    return result


def main():
    args = inference_parser(__doc__).parse_args()
    models, lr_resized, lr_tensor = prepare_inference(args)
    sr = run_inference(models, lr_tensor, args.steps, seed=args.seed)
    save_sr(sr, lr_resized, args.sr)


if __name__ == "__main__":
    main()
