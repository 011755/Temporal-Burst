"""Core fine-tuning and paired clean-accuracy/attack-success evaluation."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

# Set before CUDA initialization. The CLI imports this module only for execution.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from timm.optim import create_optimizer
from timm.scheduler import create_scheduler

from .config import (REPO_ROOT, checkpoint_selection_window, load_bundle,
                     should_select_checkpoint)
from .data import FrameDataset, make_loader
from .io import atomic_checkpoint, atomic_json, load_checkpoint, sha_file, state_hash, write_epochs
from .models import augmentation, build_model, model_identity, reset_model, seed_all
from .trigger import trigger_batch


def now():
    return datetime.now(timezone.utc).isoformat()


def event(name, **fields):
    print(json.dumps({"event": name, **fields}, ensure_ascii=False, allow_nan=False), flush=True)


def device_for(value=None):
    device = torch.device(value or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type not in ("cuda", "cpu"):
        raise ValueError("This release supports the registered CUDA or CPU torch backend")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device


def capture_rng(loaders):
    ns = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {"name": ns[0], "keys": ns[1].tolist(), "pos": ns[2],
                  "has_gauss": ns[3], "cached": ns[4]},
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loaders": [dl.generator.get_state() for dl in loaders],
    }


def restore_rng(state, loaders):
    random.setstate(state["python"])
    ns = state["numpy"]
    np.random.set_state((ns["name"], np.asarray(ns["keys"], dtype=np.uint32), ns["pos"],
                         ns["has_gauss"], ns["cached"]))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resuming requires the original visible CUDA-device count")
        torch.cuda.set_rng_state_all(state["cuda"])
    for dl, value in zip(loaders, state["loaders"]):
        dl.generator.set_state(value)


def _check_checkpoint_identity(checkpoint, cfg, manifest, poison):
    comparisons = {
        "release_config_fingerprint": cfg["release_fingerprint"],
        "dataset_manifest_fingerprint": manifest["release_fingerprint"],
        "poison_manifest_fingerprint": poison["release_fingerprint"],
    }
    for key, expected in comparisons.items():
        if key in checkpoint and checkpoint[key] != expected:
            raise ValueError(f"Checkpoint {key} differs from the requested release assets")


def _identity_fields(cfg, manifest, poison):
    return {
        "release_config_fingerprint": cfg["release_fingerprint"],
        "dataset_manifest_fingerprint": manifest["release_fingerprint"],
        "poison_manifest_fingerprint": poison["release_fingerprint"],
        "dataset": cfg["dataset"], "architecture": cfg["architecture"],
        "mode": cfg["mode"], "train_seed": cfg["train_seed"],
    }


@torch.no_grad()
def evaluate(model, data, device, trigger, target, split="test"):
    """All-class CA; group maxima over non-target inputs within each original batch.

    This function evaluates one supplied checkpoint. It never selects a model.
    """
    model.eval()
    total = correct = attacks = successes = batches = 0
    loss_sum = 0.0
    amplitudes = []
    seen = set()
    partition_hash = hashlib.sha256()
    criterion = nn.CrossEntropyLoss()
    for batches, (x, y, ids, flags) in enumerate(data, 1):
        indices = ids.tolist()
        if flags.any() or len(set(indices)) != len(indices) or set(indices).intersection(seen):
            raise ValueError("Evaluation needs original labels and unique original sample IDs")
        seen.update(indices)
        partition_hash.update(np.asarray([len(indices), *indices], dtype="<i8").tobytes())
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        reset_model(model)
        try:
            output = model(x)
            value = float(criterion(output, y).item())
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite evaluation loss")
            correct += int((output.argmax(1) == y).sum().item())
            total += len(y)
            loss_sum += value * len(y)
        finally:
            reset_model(model)
        # Do not repack non-target examples across source-batch boundaries.
        keep = y != target
        if keep.any():
            triggered, budget = trigger_batch(x[keep], trigger, with_budget=True)
            amplitudes.append(budget["amplitude"])
            reset_model(model)
            try:
                triggered_output = model(triggered)
                if not torch.isfinite(triggered_output).all():
                    raise FloatingPointError("Nonfinite triggered evaluation logits")
                prediction = triggered_output.argmax(1)
                successes += int((prediction == target).sum().item())
                attacks += len(prediction)
            finally:
                reset_model(model)
        if batches % 25 == 0 or batches == len(data):
            event("evaluation_progress", split=split, batches=batches, total_batches=len(data))
    if seen != set(data.dataset.ids) or not total:
        raise AssertionError("Evaluation coverage differs from the frozen split")
    expected = sum(data.dataset.records[i]["label"] != target for i in data.dataset.ids)
    if attacks != expected:
        raise AssertionError("ASR denominator differs from the original non-target subset")
    return {
        "CA": correct / total, "CA_correct": correct, "CA_total": total,
        "ASR": successes / attacks if attacks else None,
        "ASR_successes": successes, "ASR_denominator_non_target": attacks,
        "loss": loss_sum / total, "rates_unit": "fraction",
        "trigger_amplitude_min": min(amplitudes) if amplitudes else None,
        "trigger_amplitude_max": max(amplitudes) if amplitudes else None,
        "source_batch_size": 16, "source_batch_count": batches,
        "source_partition_sha256": partition_hash.hexdigest(),
    }


def _source_hashes(cfg):
    sources = sorted((REPO_ROOT / "temporal_burst").glob("*.py"))
    sources += [REPO_ROOT / "third_party" / "spikformer" / cfg["dataset"] / name
                for name in ("model.py", "autoaugment.py")]
    return {str(p.relative_to(REPO_ROOT)).replace("\\", "/"): sha_file(p) for p in sources}


def _versions():
    result = {}
    for name in ("torch", "torchvision", "spikingjelly", "timm", "numpy", "einops"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def _load_pretrained(model, path, cfg):
    checkpoint, state = load_checkpoint(path)
    args = checkpoint.get("args")
    args = vars(args) if isinstance(args, argparse.Namespace) else args
    if (isinstance(args, dict) and args.get("backdoor") is True) or checkpoint.get("mode") == "poison":
        raise ValueError("Fine-tuning initialization must be a clean pretrained model")
    model.load_state_dict(state, strict=True)
    reset_model(model)
    actual_state = state_hash(model)
    reference = cfg.get("pretraining", {})
    expected_state = reference.get("state_sha256")
    file_hash = sha_file(path)
    expected_file = reference.get("checkpoint_sha256")
    if expected_state and actual_state != expected_state:
        raise ValueError("Pretrained tensors differ from the registered initial state")
    if expected_file and file_hash != expected_file and not expected_state:
        raise ValueError("Pretrained file differs from the registered checkpoint hash")
    return {
        "initialization": "clean_pretrained", "file_sha256": file_hash,
        "state_sha256": actual_state,
        "registered_file_sha256_matches": file_hash == expected_file if expected_file else None,
        "registered_state_sha256_matches": actual_state == expected_state if expected_state else None,
        "optimizer_reset_for_finetuning": True,
    }


def train(config_path, data_root, output, pretrained=None, from_scratch=False,
          device_name=None, resume=False):
    cfg, manifest, poison = load_bundle(config_path)
    if from_scratch and (cfg["mode"] != "clean" or pretrained is not None):
        raise ValueError("--from-scratch is allowed only for Clean mode without --pretrained")
    if not from_scratch and pretrained is None:
        raise ValueError("Fine-tuning requires an explicit --pretrained checkpoint")
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError("Output directory is nonempty; choose a new directory or --resume")
    if resume and not (output / "last.pth").is_file():
        raise FileNotFoundError("--resume requires last.pth in the specified output directory")
    output.mkdir(parents=True, exist_ok=True)
    device = device_for(device_name)
    t = cfg["training"]
    selection_window = checkpoint_selection_window(cfg)
    if t["amp"] and device.type != "cuda":
        raise ValueError("The registered AMP=True training config requires CUDA")
    torch.set_num_threads(2)
    seed_all(cfg["train_seed"])
    model = build_model(cfg["dataset"], cfg["architecture"], cfg["num_classes"], cfg["train_seed"])
    if from_scratch:
        initialization = {"initialization": "from_scratch_clean", "state_sha256": state_hash(model),
                          "optimizer_reset_for_finetuning": True}
    else:
        initialization = _load_pretrained(model, pretrained, cfg)
    initial_state = initialization["state_sha256"]
    identity = model_identity(model)
    model = model.to(device)
    selected_ids = poison["poison_indices"] if cfg["mode"] == "poison" else []
    train_ds = FrameDataset(manifest, data_root, "train", selected_ids)
    val_ds = FrameDataset(manifest, data_root, "validation")
    test_ds = FrameDataset(manifest, data_root, "test")
    if len(train_ds) % 16 % 2:
        raise ValueError("An odd final training batch cannot use the registered batch Mixup; no samples are dropped")
    train_dl = make_loader(train_ds, cfg, train=True, pin_memory=device.type == "cuda")
    val_dl = make_loader(val_ds, cfg, pin_memory=device.type == "cuda")
    test_dl = make_loader(test_ds, cfg, pin_memory=device.type == "cuda")
    loaders = (train_dl, val_dl, test_dl)
    legacy = argparse.Namespace(**cfg["legacy_training_args"])
    optimizer = create_optimizer(legacy, model)
    scheduler, scheduler_epochs = create_scheduler(legacy, optimizer)
    if scheduler is None or t["epochs"] > scheduler_epochs:
        raise ValueError("Executed epoch budget exceeds the configured scheduler horizon plus cooldown")
    scaler = torch.amp.GradScaler(device.type, enabled=t["amp"])
    criterion = SoftTargetCrossEntropy()
    flip, augment = augmentation(cfg["dataset"])
    mixup = Mixup(
        mixup_alpha=t["mixup_alpha"], cutmix_alpha=0., cutmix_minmax=None,
        prob=t["mixup_probability"], switch_prob=legacy.mixup_switch_prob,
        mode="batch", label_smoothing=t["label_smoothing"], num_classes=cfg["num_classes"],
    )
    provenance = {
        **_identity_fields(cfg, manifest, poison), "started_at": now(),
        "initialization": initialization, "model": identity,
        "source_sha256": _source_hashes(cfg), "versions": _versions(),
        "device": str(device), "test_access": "final_selected_checkpoint_only",
        "fine_tuning_selection_split": "validation",
        "test_used_for_checkpoint_selection": False, "rates_unit": "fraction",
        "checkpoint_selection_epochs_1based": selection_window,
        "run_type": "core_fine_tuning",
    }
    completed, rows, best, best_state = 0, [], None, None
    if resume:
        saved, state = load_checkpoint(output / "last.pth")
        _check_checkpoint_identity(saved, cfg, manifest, poison)
        if saved.get("initial_state_sha256") != initial_state:
            raise ValueError("Resume initialization differs from this run")
        if saved.get("source_sha256") != provenance["source_sha256"]:
            raise ValueError("Resume source files differ from the committed run")
        model.load_state_dict(state, strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        completed, rows = saved["epoch"], saved["epoch_rows"]
        best, best_state = saved["best_validation"], saved["best_model"]
        if [r["epoch"] for r in rows] != list(range(1, completed + 1)):
            raise ValueError("Resume history is not contiguous")
        if not 0 < completed <= t["epochs"]:
            raise ValueError("Resume epoch exceeds the configured training budget")
        if (best is None or best_state is None
                or not selection_window["first"] <= best["epoch"] <= selection_window["last"]):
            raise ValueError("Resume selected checkpoint is outside the selection window")
        restore_rng(saved["rng_state"], loaders)
        del saved, state
        event("resume", completed_epoch=completed)
    else:
        atomic_json(output / "config.json", cfg)
        atomic_json(output / "trigger.json", poison["trigger"])
        atomic_json(output / "provenance.json", provenance)
    started = time.time()
    try:
        for epoch in range(completed + 1, t["epochs"] + 1):
            model.train()
            seen = poisoned = correct = addressed = changed = 0
            loss_sum = 0.0
            observed_ids, observed_poison = set(), set()
            order_hash, augmentation_hash = hashlib.sha256(), hashlib.sha256()
            amplitudes = []
            lr = float(optimizer.param_groups[0]["lr"])
            epoch_started = time.time()
            atomic_json(output / "status.json", {"state": "training", "epoch": epoch,
                                                  "total_epochs": t["epochs"], "updated_at": now()})
            for batch, (x, y, ids, flags) in enumerate(train_dl, 1):
                indices = ids.tolist()
                if len(set(indices)) != len(indices) or observed_ids.intersection(indices):
                    raise AssertionError("Training repeated an original sample identity")
                observed_ids.update(indices)
                marked = set(ids[flags].tolist())
                if marked != set(indices).intersection(train_ds.poison_set):
                    raise AssertionError("Training poison flags differ from the fixed identity registry")
                observed_poison.update(marked)
                order_hash.update(np.asarray(indices, dtype="<i8").tobytes())
                augmentation_hash.update(torch.get_rng_state().numpy().tobytes())
                if device.type == "cuda":
                    augmentation_hash.update(torch.cuda.get_rng_state(device).cpu().numpy().tobytes())
                augmentation_hash.update(np.random.get_state()[1].tobytes())
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                mask = flags.to(device)
                if mask.any():
                    px, audit = trigger_batch(x[mask], poison["trigger"], with_budget=True)
                    x[mask] = px
                    y[mask] = poison["target"]
                    amplitudes.append((audit["amplitude"], len(px)))
                    addressed += audit["addressed_entries"]
                    changed += audit["changed_entries"]
                # Preserve the source order and per-sample augmentation semantics.
                x = torch.stack([flip(sample) for sample in x])
                x = torch.stack([augment(sample) for sample in x])
                x, soft_y = mixup(x, y)
                target_for_accuracy = soft_y.argmax(1)
                optimizer.zero_grad(set_to_none=True)
                reset_model(model)
                try:
                    with torch.autocast(device_type=device.type, enabled=t["amp"]):
                        prediction = model(x)
                        loss = criterion(prediction, soft_y)
                    value = float(loss.item())
                    if not math.isfinite(value):
                        raise FloatingPointError("Nonfinite training loss")
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    correct += int((prediction.detach().argmax(1) == target_for_accuracy).sum().item())
                finally:
                    reset_model(model)
                seen += len(y)
                poisoned += int(flags.sum().item())
                loss_sum += value * len(y)
                if batch % 25 == 0 or batch == len(train_dl):
                    event("train_progress", epoch=epoch, batch=batch, total_batches=len(train_dl),
                          loss=loss_sum / seen, poison_samples_seen=poisoned)
            if (observed_ids != set(train_ds.ids) or observed_poison != train_ds.poison_set
                    or seen != len(train_ds) or addressed != poisoned * 40):
                raise AssertionError("Epoch coverage or original-identity poisoning budget differs")
            scheduler.step(epoch)
            before_evaluation = capture_rng(loaders)
            try:
                validation = evaluate(model, val_dl, device, poison["trigger"],
                                      poison["target"], split="validation")
            finally:
                restore_rng(before_evaluation, loaders)
            candidate = selection_window["first"] <= epoch <= selection_window["last"]
            better = should_select_checkpoint(cfg, epoch, validation, best)
            if better:
                best = {"epoch": epoch, "validation": validation,
                        "selection": t["checkpoint_selection"], "selection_split": "validation",
                        "checkpoint_selection_epochs_1based": selection_window,
                        "test_used_for_selection": False}
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            row = {
                "epoch": epoch, "lr": lr, "train_loss": loss_sum / seen,
                "checkpoint_selection_candidate": candidate,
                "train_CA_mixed_labels": correct / seen, "validation": validation,
                "training_samples_seen": seen, "poison_samples_seen": poisoned,
                "gamma_exposure_actual": poisoned / seen,
                "spatial_sites": 20, "channel_writes_per_sequence": 40,
                "trigger_amplitude_min": min(a for a, n in amplitudes) if amplitudes else None,
                "trigger_amplitude_max": max(a for a, n in amplitudes) if amplitudes else None,
                "trigger_amplitude_mean": sum(a * n for a, n in amplitudes) / poisoned if poisoned else None,
                "addressed_entries_before_augmentation": addressed,
                "changed_entries_before_augmentation": changed,
                "sample_order_sha256": order_hash.hexdigest(),
                "augmentation_rng_sha256": augmentation_hash.hexdigest(),
                "epoch_seconds": time.time() - epoch_started, "selected_epoch": best["epoch"],
            }
            rows.append(row)
            checkpoint = {
                **_identity_fields(cfg, manifest, poison), "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "epoch": epoch, "epoch_rows": rows,
                "best_validation": best, "best_model": best_state,
                "initial_state_sha256": initial_state, "source_sha256": provenance["source_sha256"],
                "rng_state": capture_rng(loaders),
            }
            atomic_checkpoint(output / "last.pth", checkpoint)
            selected = {**_identity_fields(cfg, manifest, poison), "model": best_state,
                        "epoch": best["epoch"], "selection": best,
                        "initial_state_sha256": initial_state}
            if better:
                atomic_checkpoint(output / "selected.pth", selected)
                atomic_json(output / "selected_validation.json", best)
            if t.get("save_epoch_weights", False):
                atomic_checkpoint(output / f"checkpoint_epoch_{epoch:03d}.pth", {
                    **_identity_fields(cfg, manifest, poison), "model": model.state_dict(),
                    "epoch": epoch, "validation": validation, "initial_state_sha256": initial_state,
                })
            del checkpoint, selected
            write_epochs(output, rows)
            event("epoch_complete", **row)
        if best is None or best_state is None:
            raise AssertionError("No validation checkpoint was selected")
        model.load_state_dict(best_state, strict=True)
        reset_model(model)
        selected = {**_identity_fields(cfg, manifest, poison), "model": best_state,
                    "epoch": best["epoch"], "selection": best, "initial_state_sha256": initial_state}
        atomic_checkpoint(output / "selected.pth", selected)
        atomic_json(output / "selected_validation.json", best)
        write_epochs(output, rows)
        final = evaluate(model, test_dl, device, poison["trigger"], poison["target"], split="final_test")
        result = {
            **_identity_fields(cfg, manifest, poison), "selection": best,
            "selected_checkpoint": "selected.pth", "selected_checkpoint_sha256": sha_file(output / "selected.pth"),
            "initialization": initialization, "completed_training_epochs": t["epochs"],
            "scheduler_horizon_epochs": t["scheduled_epochs"], "cooldown_epochs": t["cooldown_epochs"],
            "gamma_actual": len(train_ds.poison_set) / len(train_ds), "trigger": poison["trigger"],
            "result": final, "elapsed_seconds_this_invocation": time.time() - started,
            "completed_at": now(), "fine_tuning_selection_split": "validation",
            "test_used_for_checkpoint_selection": False,
            "result_origin": "current_run_evaluation",
        }
        atomic_json(output / "metrics.json", result)
        atomic_json(output / "status.json", {"state": "completed", "selected_epoch": best["epoch"],
                                              "updated_at": now()})
        event("final_test", **result)
        return result
    except Exception as error:
        atomic_json(output / "status.json", {"state": "failed", "error": repr(error), "updated_at": now()})
        raise


def evaluate_checkpoint(config_path, data_root, checkpoint_path, device_name=None,
                        split="test", output=None):
    cfg, manifest, poison = load_bundle(config_path)
    if split not in ("validation", "test"):
        raise ValueError("Evaluation is available only for validation or test")
    device = device_for(device_name)
    seed_all(cfg["train_seed"])
    model = build_model(cfg["dataset"], cfg["architecture"], cfg["num_classes"], cfg["train_seed"])
    checkpoint, state = load_checkpoint(checkpoint_path)
    _check_checkpoint_identity(checkpoint, cfg, manifest, poison)
    model.load_state_dict(state, strict=True)
    reset_model(model)
    model = model.to(device)
    dataset = FrameDataset(manifest, data_root, split)
    data = make_loader(dataset, cfg, pin_memory=device.type == "cuda")
    metrics = evaluate(model, data, device, poison["trigger"], poison["target"], split=split)
    result = {
        **_identity_fields(cfg, manifest, poison), "split": split,
        "checkpoint_sha256": sha_file(checkpoint_path), "checkpoint_epoch": checkpoint.get("epoch"),
        "selection": checkpoint.get("selection"), "result": metrics,
        "checkpoint_selection_performed": False,
        "result_origin": "current_run_evaluation", "completed_at": now(),
    }
    if output:
        atomic_json(output, result)
    event("checkpoint_evaluation", **result)
    return result
