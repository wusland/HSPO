"""Train HSPO using Accelerate and a preference pair manifest."""

import argparse
import logging
import os
from pathlib import Path

import torch
import yaml
from accelerate.utils import set_seed
from torch.utils.data import DataLoader

from src.config.dpo_config import DPOConfig
from src.dataloaders.dpo_dataset import DPOPreferenceDataset
from src.models import load_models
from src.trainers.dpo_trainer import FluxDPOTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/dpo.yaml"
    )
    for name in (
        "pretrained_model_path",
        "controlnet_path",
        "dpo_dataset_path",
        "output_dir",
        "run_name",
    ):
        p.add_argument("--" + name)
    for name in (
        "max_train_steps",
        "gradient_accumulation_steps",
        "train_batch_size",
        "lr_warmup_steps",
    ):
        p.add_argument("--" + name, type=int)
    args = vars(p.parse_args())
    data = yaml.safe_load(args.pop("config").read_text())
    data.update({k: v for k, v in args.items() if v is not None})
    config = DPOConfig(**data)
    if (
        min(
            config.max_train_steps,
            config.gradient_accumulation_steps,
            config.train_batch_size,
            config.save_freq,
        )
        < 1
    ):
        p.error("Training counts must be positive")
    if config.resolution <= 0 or config.resolution % 16 or config.mixed_precision != "bf16":
        p.error("Use BF16 and a resolution divisible by 16")
    return config


def main():
    config = parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires a BF16-capable GPU")
    set_seed(config.seed)
    run = Path(config.output_dir) / config.exp_name / config.run_name
    if any(run.glob("checkpoint-*")):
        raise FileExistsError(f"Choose a new run_name: {run}")
    if int(os.environ.get("RANK", 0)) == 0:
        run.mkdir(parents=True, exist_ok=True)
        (run / "dpo_config.yaml").write_text(yaml.safe_dump(config.to_dict()))
    dataset = DPOPreferenceDataset(
        manifest_path=config.dpo_dataset_path, resolution=config.resolution
    )
    if config.train_shuffle:
        g = torch.Generator()
        g.manual_seed(config.train_shuffle_seed)
        dataloader = DataLoader(
            dataset, batch_size=config.train_batch_size, shuffle=True, num_workers=0, generator=g
        )
        logger.info(f"Dataloader: shuffle=True, seed={config.train_shuffle_seed}")
    else:
        dataloader = DataLoader(
            dataset, batch_size=config.train_batch_size, shuffle=False, num_workers=0
        )
        logger.info("Dataloader: shuffle=False")
    logger.info(f"Dataset: {len(dataset)} pairs")

    models = load_models(config)
    trainer = FluxDPOTrainer(config=config, models=models, dataloader=dataloader)
    trainer.train()
    logger.info("Done!")


if __name__ == "__main__":
    main()
