from dataclasses import dataclass
from typing import Optional


@dataclass
class DPOConfig:
    pretrained_model_path: str = "models/FLUX.1-dev"
    controlnet_path: str = "models/c-flux/model.safetensors"
    dpo_dataset_path: str = "data/pairs/pairs.jsonl"
    beta_dpo: float = 1000.0
    lambda_mse: float = 1.0
    train_batch_size: int = 1
    cn_lora_lr: float = 4e-05
    tf_lora_lr: float = 1e-04
    allow_tf32: bool = True
    gradient_accumulation_steps: int = 64
    max_grad_norm: float = 0.5
    mixed_precision: str = "bf16"
    enable_gradient_checkpointing: bool = False
    resolution: int = 512
    num_double_layers: int = 4
    num_single_layers: int = 0
    guidance_scale: float = 2.5
    controlnet_conditioning_scale: float = 1.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_weight_decay: float = 0.0001
    adam_epsilon: float = 1e-08
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 12
    max_train_steps: Optional[int] = 500
    lora_rank: int = 64
    lora_alpha: int = 16
    lora_target_modules: str = "to_q,to_k,to_v,to_out.0"
    lora_dropout: float = 0.1
    cn_lora_rank: int = 32
    cn_lora_alpha: int = 8
    cn_lora_target_modules: str = "to_q,to_k,to_v,to_out.0"
    cn_lora_dropout: float = 0.1
    output_dir: str = "runs"
    exp_name: str = "flux_dpo"
    run_name: str = "hspo"
    save_freq: int = 10
    seed: int = 42
    train_shuffle: bool = True
    train_shuffle_seed: int = 42

    def to_dict(self):
        allowed = (int, float, str, bool)
        return {k: v for k, v in self.__dict__.items() if isinstance(v, allowed) or v is None}
