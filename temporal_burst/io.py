"""Atomic output and checkpoint helpers, independent of the original server paths."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def atomic_checkpoint(path, document):
    import torch
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(document, temporary)
    os.replace(temporary, path)


def write_epochs(path, rows):
    atomic_json(Path(path) / "epochs.json", rows)
    flat = []
    for row in rows:
        record = {key: value for key, value in row.items() if not isinstance(value, dict)}
        for key in ("CA", "ASR", "loss", "CA_correct", "CA_total", "ASR_successes",
                    "ASR_denominator_non_target"):
            record["validation_" + key] = row["validation"][key]
        flat.append(record)
    target = Path(path) / "epochs.csv"
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]) if flat else [])
        writer.writeheader()
        writer.writerows(flat)
    os.replace(temporary, target)


def load_checkpoint(path):
    import torch
    # Historical clean checkpoints contain a simple argparse.Namespace. Allow
    # this known metadata type while retaining weights-only tensor loading.
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a state_dict or a dict containing model/state_dict")
    if "model" in checkpoint:
        state = checkpoint["model"]
    elif "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    else:
        state = checkpoint
    if not isinstance(state, dict) or not state or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError("Checkpoint does not contain a tensor state_dict")
    return checkpoint, state


def state_hash(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()
