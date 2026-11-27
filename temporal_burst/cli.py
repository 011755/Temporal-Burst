"""Command-line entry points; --help and config validation need no torch import."""
import argparse
import json
from pathlib import Path

from .config import load_bundle, resolve_inside


def validate_data_files(manifest, data_root):
    checked = set()
    for name in ("train", "validation", "test"):
        for sample_id in manifest["splits"][name]:
            if sample_id in checked:
                continue
            record = manifest["records"][sample_id]
            path = resolve_inside(data_root, record["relative_path"], "frame path")
            if not path.is_file() or path.stat().st_size != record["size"]:
                raise ValueError(f"Missing frame or size mismatch: {path}")
            checked.add(sample_id)
    return len(checked)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Temporal Burst: portable core fine-tuning and CA/ASR evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate", "validate"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True, type=Path)
        command.add_argument("--data-root", type=Path, required=name != "validate")
        command.add_argument("--validate-data", action="store_true", help="Check all referenced frame paths and byte sizes")
        if name != "validate":
            command.add_argument("--device", help="Default: cuda:0 if available, otherwise cpu")
        if name == "train":
            initialization = command.add_mutually_exclusive_group(required=True)
            initialization.add_argument("--pretrained", type=Path)
            initialization.add_argument("--from-scratch", action="store_true", help="Clean mode only; a new initialization experiment")
            command.add_argument("--output", required=True, type=Path)
            command.add_argument("--resume", action="store_true", help="Resume last.pth in --output with identical assets and sources")
        elif name == "evaluate":
            command.add_argument("--checkpoint", required=True, type=Path)
            command.add_argument("--split", choices=("validation", "test"), default="test")
            command.add_argument("--output", type=Path, help="Optional metrics JSON file")
    args = parser.parse_args(argv)
    cfg, manifest, poison = load_bundle(args.config)
    checked = None
    if args.validate_data:
        if args.data_root is None:
            parser.error("--validate-data requires --data-root")
        checked = validate_data_files(manifest, args.data_root)
    if args.command == "validate":
        print(json.dumps({
            "release_config_fingerprint": cfg["release_fingerprint"],
            "dataset_manifest_fingerprint": manifest["release_fingerprint"],
            "poison_manifest_fingerprint": poison["release_fingerprint"],
            "dataset": cfg["dataset"], "architecture": cfg["architecture"],
            "mode": cfg["mode"], "train_seed": cfg["train_seed"],
            "split_counts": {k: len(manifest["splits"][k]) for k in ("train", "validation", "test")},
            "poison_identities": len(poison["poison_indices"]), "spatial_sites": 20,
            "channel_writes_per_sequence": 40, "frame_files_checked": checked,
        }, indent=2))
        return
    from .engine import evaluate_checkpoint, train
    if args.command == "train":
        train(args.config, args.data_root, args.output, pretrained=args.pretrained,
              from_scratch=args.from_scratch, device_name=args.device, resume=args.resume)
    else:
        evaluate_checkpoint(args.config, args.data_root, args.checkpoint,
                            device_name=args.device, split=args.split, output=args.output)
