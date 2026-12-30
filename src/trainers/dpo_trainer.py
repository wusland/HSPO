"""FluxDPOTrainer for masked preference learning with paired GT supervision."""

import logging
import os
from collections import defaultdict

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import (
    DistributedDataParallelKwargs,
    ProjectConfiguration,
)
from torch.utils.data import DataLoader

from src.config.dpo_config import DPOConfig

logger = logging.getLogger(__name__)


class FluxDPOTrainer:
    """Train ControlNet and DiT adapters with masked DPO and paired GT supervision."""

    def __init__(
        self,
        config: DPOConfig,
        models: dict,
        dataloader: DataLoader,
    ):
        self.config = config
        self.dataloader = dataloader
        project_config = ProjectConfiguration(
            project_dir=config.output_dir,
            logging_dir=os.path.join(config.output_dir, "logs"),
        )
        self.accelerator = Accelerator(
            mixed_precision=config.mixed_precision,
            project_config=project_config,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
        )
        torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
        self.device = self.accelerator.device

        self.weight_dtype = torch.bfloat16
        self.vae = models["vae"].requires_grad_(False).eval().to(self.device)
        self.transformer = models["transformer"]
        self.controlnet = models["controlnet"]
        self._empty_prompt_embeds = models["empty_prompt_embeds"].to(
            device=self.device, dtype=self.weight_dtype
        )
        self._empty_pooled_embeds = models["empty_pooled_embeds"].to(
            device=self.device, dtype=self.weight_dtype
        )

        self._guidance_embeds = self.controlnet.config.guidance_embeds
        self._apply_lora()
        for model_name, model in [
            ("ControlNet", self.controlnet),
            ("Transformer", self.transformer),
        ]:
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.data = p.data.float()
                else:
                    p.data = p.data.to(self.weight_dtype)

            model.train().to(self.device)
            if config.enable_gradient_checkpointing:
                model.base_model.model.enable_gradient_checkpointing()
        cn_params = list(filter(lambda p: p.requires_grad, self.controlnet.parameters()))
        tf_params = list(filter(lambda p: p.requires_grad, self.transformer.parameters()))
        param_groups = [
            {"params": cn_params, "lr": config.cn_lora_lr, "name": "controlnet_lora"},
            {"params": tf_params, "lr": config.tf_lora_lr, "name": "transformer_lora"},
        ]
        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=0.0,
            betas=(config.adam_beta1, config.adam_beta2),
            weight_decay=config.adam_weight_decay,
            eps=config.adam_epsilon,
        )
        from diffusers import get_scheduler

        self.max_train_steps = config.max_train_steps
        processes = self.accelerator.num_processes
        warmup = config.lr_warmup_steps
        self.lr_scheduler = get_scheduler(
            config.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=warmup * processes,
            num_training_steps=self.max_train_steps * processes,
        )
        (self.controlnet, self.transformer, self.optimizer, self.dataloader, self.lr_scheduler) = (
            self.accelerator.prepare(
                self.controlnet,
                self.transformer,
                self.optimizer,
                self.dataloader,
                self.lr_scheduler,
            )
        )

    def _apply_lora(self):
        from peft import LoraConfig, get_peft_model

        cn_targets = [t.strip() for t in self.config.cn_lora_target_modules.split(",")]
        cn_config = LoraConfig(
            r=self.config.cn_lora_rank,
            lora_alpha=self.config.cn_lora_alpha,
            target_modules=cn_targets,
            lora_dropout=self.config.cn_lora_dropout,
            bias="none",
        )
        self.controlnet = get_peft_model(self.controlnet, cn_config)
        logger.info("ControlNet LoRA:")
        self.controlnet.print_trainable_parameters()

        tf_targets = [t.strip() for t in self.config.lora_target_modules.split(",")]
        tf_config = LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            target_modules=tf_targets,
            lora_dropout=self.config.lora_dropout,
            bias="none",
        )
        self.transformer = get_peft_model(self.transformer, tf_config)
        logger.info("Transformer LoRA:")
        self.transformer.print_trainable_parameters()

    def _pack_latents(self, latents, batch_size):
        """Pack [B, C, H, W] → [B, (H/2)*(W/2), C*4] for FLUX."""
        B, C, H, W = latents.shape
        return (
            latents.view(B, C, H // 2, 2, W // 2, 2)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(B, (H // 2) * (W // 2), C * 4)
        )

    def _downsample_mask_to_packed(self, mask):
        """Pixel mask [B, 1, H, W] → packed grid [B, seq, 1]."""
        latent_size = self.config.resolution // 8
        packed_size = latent_size // 2  # 2x2 packing
        mask_lat = F.adaptive_avg_pool2d(mask, latent_size)
        mask_packed = F.adaptive_avg_pool2d(mask_lat, packed_size)
        B = mask.shape[0]
        return mask_packed.reshape(B, packed_size * packed_size, 1)

    def _compute_weighted_mse_packed(self, pred, target, mask_packed):
        """Return the weighted mean of per-token errors for each sample."""
        error = (pred.float() - target.float()).pow(2)  # [B, seq, C]
        spatial_error = error.mean(dim=-1, keepdim=True)  # [B, seq, 1]
        weighted = spatial_error * mask_packed
        mask_sum = mask_packed.sum(dim=[1, 2]).clamp(min=1e-8)
        return weighted.sum(dim=[1, 2]) / mask_sum

    def _encode_latents(self, images):
        """Encode images in [0, 1] with the FP32 VAE and apply FLUX latent scaling."""
        with torch.no_grad():
            images_vae = images.to(dtype=torch.float32) * 2.0 - 1.0
            latents = self.vae.encode(images_vae).latent_dist.sample()
            latents = (latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        return latents.to(dtype=self.weight_dtype)

    def _encode_text(self, prompts):
        """Repeat the cached empty prompt embeddings for the batch."""
        B = len(prompts) if isinstance(prompts, (list, tuple)) else 1
        prompt_embeds = self._empty_prompt_embeds.repeat(B, 1, 1).to(
            device=self.device, dtype=self.weight_dtype
        )
        pooled_embeds = self._empty_pooled_embeds.repeat(B, 1).to(
            device=self.device, dtype=self.weight_dtype
        )
        return prompt_embeds, pooled_embeds

    def _prepare_lr_cond(self, lr_images):
        """Pack LR latents for ControlNet conditioning."""
        with torch.no_grad():
            lr_vae = lr_images.to(dtype=torch.float32) * 2.0 - 1.0
            lr_latents = self.vae.encode(lr_vae).latent_dist.sample()
            lr_latents = (
                lr_latents - self.vae.config.shift_factor
            ) * self.vae.config.scaling_factor
        return self._pack_latents(lr_latents.to(dtype=self.weight_dtype), lr_latents.shape[0])

    def _prepare_latent_ids(self, latent_h, latent_w):
        """Build shared spatial position IDs without a batch dimension."""
        ids = torch.zeros(latent_h // 2, latent_w // 2, 3)
        ids[..., 1] = ids[..., 1] + torch.arange(latent_h // 2)[:, None]
        ids[..., 2] = ids[..., 2] + torch.arange(latent_w // 2)[None, :]
        return ids.reshape(-1, 3).to(device=self.device, dtype=self.weight_dtype)

    def _call_transformer(
        self,
        hidden_states,
        timestep,
        guidance,
        pooled_projections,
        encoder_hidden_states,
        controlnet_block_samples,
        controlnet_single_block_samples,
        txt_ids,
        img_ids,
        override_transformer=None,
    ):

        tf = self.transformer if override_transformer is None else override_transformer
        with torch.amp.autocast("cuda", enabled=True, dtype=self.weight_dtype):
            return tf(
                hidden_states=hidden_states,
                timestep=timestep,
                guidance=guidance,
                pooled_projections=pooled_projections,
                encoder_hidden_states=encoder_hidden_states,
                controlnet_block_samples=controlnet_block_samples,
                controlnet_single_block_samples=controlnet_single_block_samples,
                txt_ids=txt_ids,
                img_ids=img_ids,
                return_dict=False,
            )[0]

    def step(self, batch, global_step):
        B = batch["lr_image"].shape[0]
        lr_images = batch["lr_image"].to(self.device)
        preferred = batch["preferred_image"].to(self.device)
        dispreferred = batch["dispreferred_image"].to(self.device)
        prompts = batch.get("prompt", [""] * B)

        latents_w = self._encode_latents(preferred).to(dtype=self.weight_dtype)
        latents_l = self._encode_latents(dispreferred).to(dtype=self.weight_dtype)
        _, _, H_lat, W_lat = latents_w.shape

        prompt_embeds, pooled_embeds = self._encode_text(prompts)
        prompt_embeds_3B = prompt_embeds.repeat(3, 1, 1)
        pooled_3B = pooled_embeds.repeat(3, 1)
        # Keep GT last so the reference model can use the first two batches.
        latents_gt = self._encode_latents(batch["gt_image"].to(self.device))
        latents = torch.cat([latents_w, latents_l, latents_gt], dim=0)

        # Share the timestep and noise across the chosen, rejected, and GT branches.
        timesteps = torch.rand(B, device=self.device, dtype=self.weight_dtype)
        timesteps_3B = timesteps.repeat(3)

        noise = torch.randn_like(latents_w)
        noise = torch.cat([noise, noise, noise], dim=0)

        t_expand = timesteps_3B.view(-1, 1, 1, 1)
        noisy_latents = (1.0 - t_expand) * latents + t_expand * noise

        velocity_target = noise - latents

        packed_noisy = self._pack_latents(noisy_latents, 3 * B)
        packed_target = self._pack_latents(velocity_target, 3 * B)

        lr_cond = self._prepare_lr_cond(lr_images).to(dtype=self.weight_dtype)
        lr_cond_3B = lr_cond.repeat(3, 1, 1)

        latent_ids = self._prepare_latent_ids(H_lat, W_lat)
        text_ids = torch.zeros(
            prompt_embeds_3B.shape[1], 3, device=self.device, dtype=self.weight_dtype
        )

        guidance = None
        if self._guidance_embeds:
            guidance = torch.full(
                (3 * B,), self.config.guidance_scale, device=self.device, dtype=self.weight_dtype
            )

        def predict(cn, tf, batch_size):
            inputs = dict(
                hidden_states=packed_noisy[:batch_size],
                timestep=timesteps_3B[:batch_size],
                guidance=guidance[:batch_size] if guidance is not None else None,
                pooled_projections=pooled_3B[:batch_size],
                encoder_hidden_states=prompt_embeds_3B[:batch_size],
                txt_ids=text_ids,
                img_ids=latent_ids,
            )
            with torch.amp.autocast("cuda", dtype=self.weight_dtype):
                controlnet_block_samples, controlnet_single_block_samples = cn(
                    **inputs,
                    controlnet_cond=lr_cond_3B[:batch_size],
                    conditioning_scale=self.config.controlnet_conditioning_scale,
                    return_dict=False,
                )
            return self._call_transformer(
                **inputs,
                controlnet_block_samples=controlnet_block_samples,
                controlnet_single_block_samples=controlnet_single_block_samples,
                override_transformer=tf,
            )

        mask_packed = self._downsample_mask_to_packed(
            batch["mask"].to(self.device, dtype=self.weight_dtype)
        )
        spatial_weights_2B = mask_packed.repeat(2, 1, 1)
        cn_peft = self.accelerator.unwrap_model(self.controlnet)
        tf_peft = self.accelerator.unwrap_model(self.transformer)
        with torch.no_grad(), cn_peft.disable_adapter(), tf_peft.disable_adapter():
            ref_pred = predict(cn_peft, tf_peft, 2 * B)
            ref_losses = self._compute_weighted_mse_packed(
                ref_pred, packed_target[: 2 * B], spatial_weights_2B
            )
            ref_losses_w, ref_losses_l = ref_losses.chunk(2)
            ref_diff = ref_losses_w - ref_losses_l

        model_pred = predict(self.controlnet, self.transformer, 3 * B)
        return self._compute_losses(
            model_pred, packed_target, spatial_weights_2B, ref_diff, global_step
        )

    def _compute_losses(self, model_pred, packed_target, spatial_weights_2B, ref_diff, global_step):
        B = ref_diff.shape[0]
        model_losses = self._compute_weighted_mse_packed(
            model_pred[: 2 * B], packed_target[: 2 * B], spatial_weights_2B
        )
        model_losses_w, model_losses_l = model_losses.chunk(2)
        model_diff = model_losses_w - model_losses_l
        dpo_delta = model_diff - ref_diff
        scale_term = -0.5 * self.config.beta_dpo
        sample_terms = torch.clamp(scale_term * dpo_delta, min=-100, max=100)
        per_sample_dpo = -F.logsigmoid(sample_terms)

        loss_dpo = per_sample_dpo.mean()
        # Only the paired GT branch contributes to the auxiliary loss.
        loss_mse = self._compute_weighted_mse_packed(
            model_pred[2 * B :], packed_target[2 * B :], spatial_weights_2B[:B]
        ).mean()
        loss = loss_dpo + self.config.lambda_mse * loss_mse
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {global_step}")
        return loss, dict(loss=loss.item(), loss_dpo=loss_dpo.item(), loss_mse=loss_mse.item())

    def train(self):
        global_step = 0
        epoch_info = defaultdict(list)
        while global_step < self.max_train_steps:
            for batch in self.dataloader:
                with self.accelerator.accumulate(self.controlnet, self.transformer):
                    loss, info = self.step(batch, global_step)
                    self.accelerator.backward(loss)

                    if self.accelerator.sync_gradients:
                        params_to_clip = [
                            p for p in self.controlnet.parameters() if p.requires_grad
                        ]
                        params_to_clip += [
                            p for p in self.transformer.parameters() if p.requires_grad
                        ]
                        grad_norm_pre = self.accelerator.clip_grad_norm_(
                            params_to_clip, self.config.max_grad_norm
                        )
                        info["grad_norm_pre"] = grad_norm_pre

                        if not torch.isfinite(grad_norm_pre):
                            raise FloatingPointError("Non-finite gradient")
                        self.optimizer.step()
                        self.lr_scheduler.step()
                        self.optimizer.zero_grad()
                for k, v in info.items():
                    epoch_info[k].append(v)
                if self.accelerator.sync_gradients:
                    global_step += 1
                    avg = {k: sum(v) / len(v) for k, v in epoch_info.items()}
                    self.accelerator.print(
                        f"Step {global_step}/{self.max_train_steps} {avg}", flush=True
                    )
                    epoch_info.clear()
                    if (
                        global_step % self.config.save_freq == 0
                        or global_step == self.max_train_steps
                    ):
                        self.save_checkpoint(global_step)
                    if global_step >= self.max_train_steps:
                        break
        self.accelerator.end_training()

    def save_checkpoint(self, global_step):
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            save_dir = os.path.join(
                self.config.output_dir,
                self.config.exp_name,
                self.config.run_name,
                f"checkpoint-{global_step}",
            )
            cn_unwrapped = self.accelerator.unwrap_model(self.controlnet)
            cn_unwrapped.save_pretrained(
                os.path.join(save_dir, "controlnet_lora"), safe_serialization=True
            )
            tf_unwrapped = self.accelerator.unwrap_model(self.transformer)
            tf_unwrapped.save_pretrained(
                os.path.join(save_dir, "transformer_lora"), safe_serialization=True
            )

        self.accelerator.wait_for_everyone()
