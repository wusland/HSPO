import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class DPOPreferenceDataset(Dataset):
    """Load preference pairs with nonempty masks from a JSON Lines manifest."""

    def __init__(self, manifest_path: str | Path, resolution: int = 512):
        super().__init__()
        self.resolution = resolution
        self.img_to_tensor = transforms.ToTensor()
        manifest = Path(manifest_path)
        self.samples = []
        fields = ("lr", "preferred", "dispreferred", "mask", "gt")
        with manifest.open(encoding="utf-8") as entries:
            for number, line in enumerate(entries, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                sample = {}
                for key in fields:
                    value = record.get(key) if isinstance(record, dict) else None
                    if (
                        not isinstance(value, str)
                        or not value
                        or Path(value).is_absolute()
                        or ".." in Path(value).parts
                    ):
                        raise ValueError(f"{manifest}:{number}: expected a relative path for {key}")
                    path = manifest.parent / value
                    if not path.is_file():
                        raise FileNotFoundError(f"{manifest}:{number}: {path}")
                    sample[key] = path
                with Image.open(sample["mask"]) as mask:
                    if mask.convert("L").getbbox() is None:
                        continue
                self.samples.append(sample)
        if not self.samples:
            raise ValueError(f"No preference pairs with nonempty masks in {manifest}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        fname = sample["preferred"].name
        lr = Image.open(sample["lr"]).convert("RGB")
        preferred = Image.open(sample["preferred"]).convert("RGB")
        dispreferred = Image.open(sample["dispreferred"]).convert("RGB")
        gt = Image.open(sample["gt"]).convert("RGB")
        mask = self._load_mask_from_path(sample["mask"])
        size = (self.resolution,) * 2
        if any(im.size != size for im in (preferred, dispreferred, gt)) or mask.shape[1:] != size:
            raise ValueError(f"Expected aligned {size} training images for {fname}")
        if lr.width != lr.height:
            raise ValueError(f"LR aspect ratio mismatch for {fname}")
        lr = lr.resize(size, Image.Resampling.BICUBIC)
        prompt = ""
        example = {
            "lr_image": self.img_to_tensor(lr),
            "preferred_image": self.img_to_tensor(preferred),
            "dispreferred_image": self.img_to_tensor(dispreferred),
            "prompt": prompt,
        }

        example["gt_image"] = self.img_to_tensor(gt)
        example["mask"] = mask
        return example

    def _load_mask_from_path(self, mask_path):
        mask = Image.open(mask_path).convert("L")
        mask = transforms.ToTensor()(mask)

        mask_max = mask.max()
        if mask_max > 1e-8:
            mask = mask / mask_max
        return mask
