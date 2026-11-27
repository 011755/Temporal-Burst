"""Raw count-frame loading; poisoning happens after collation in the engine."""
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize

from .config import resolve_inside


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def read_frame(path):
    with np.load(path, allow_pickle=False) as obj:
        if "frames" not in obj:
            raise ValueError(f"Missing frames array: {path}")
        x = torch.from_numpy(np.asarray(obj["frames"], dtype=np.float32).copy())
    if x.ndim != 4 or tuple(x.shape[:2]) != (16, 2):
        raise ValueError(f"Expected [16,2,H,W] frames, got {tuple(x.shape)}: {path}")
    if not torch.isfinite(x).all() or (x < 0).any():
        raise ValueError(f"Expected finite, nonnegative event-count frames: {path}")
    if tuple(x.shape[-2:]) != (128, 128):
        x = resize(x, [128, 128], interpolation=InterpolationMode.BILINEAR, antialias=True)
    return x.contiguous()


class FrameDataset(Dataset):
    """IDs are record-list indices; original labels are retained until batch injection."""
    def __init__(self, manifest, data_root, split, poison_indices=()):
        self.records = manifest["records"]
        self.ids = manifest["splits"][split]
        self.data_root = Path(data_root).resolve()
        if not self.data_root.is_dir():
            raise ValueError(f"Data root does not exist: {self.data_root}")
        self.poison_set = set(poison_indices)
        if self.poison_set and (split != "train" or not self.poison_set.issubset(self.ids)):
            raise ValueError("Only registered train identities can carry poison flags")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        sample_id = self.ids[index]
        record = self.records[sample_id]
        path = resolve_inside(self.data_root, record["relative_path"], "frame path")
        if path.stat().st_size != record["size"]:
            raise ValueError(f"Frame-file size differs from the frozen release manifest: {path}")
        x = read_frame(path)
        return x, record["label"], sample_id, sample_id in self.poison_set


def make_loader(dataset, cfg, train=False, pin_memory=False):
    return DataLoader(
        dataset, batch_size=16, shuffle=train, drop_last=False,
        num_workers=cfg["training"]["workers"], pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(cfg["train_seed"]),
        worker_init_fn=seed_worker,
    )
