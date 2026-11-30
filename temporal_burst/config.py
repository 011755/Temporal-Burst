"""Portable JSON assets and checks that do not import a training framework."""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath


REPO_ROOT = Path(__file__).resolve().parent.parent
DATASETS = {"cifar10dvs": 10, "dvs128": 11, "n_caltech101": 101, "n_mnist": 10}
CLEAN_SELECTION = "max_validation_CA_then_min_validation_loss_then_earliest_epoch"
POISON_SELECTION = (
    "max_validation_ASR_then_max_validation_CA_then_earliest_epoch"
)


def fingerprint(document):
    """Hash canonical JSON, excluding only its own release_fingerprint field."""
    value = {k: v for k, v in document.items() if k != "release_fingerprint"}
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def verify_asset(document, name):
    if not isinstance(document, dict):
        raise ValueError(f"{name} must be a JSON object")
    actual = fingerprint(document)
    if document.get("release_fingerprint") != actual:
        raise ValueError(f"{name}: missing or incorrect release_fingerprint")
    return actual


def relative_path(value, name):
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{name} must be a nonempty relative POSIX path")
    posix = PurePosixPath(value)
    if posix.is_absolute() or PureWindowsPath(value).drive or ".." in posix.parts:
        raise ValueError(f"{name} must stay inside its specified root")
    return posix


def resolve_inside(root, value, name):
    relative_path(value, name)
    root = Path(root).resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{name} resolves outside its specified root")
    return path


def integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def validate_trigger(trigger):
    if not isinstance(trigger, dict):
        raise ValueError("A saved trigger object is required")
    if (trigger.get("size") != [128, 128] or trigger.get("channels") != [0, 1]
            or trigger.get("onset_1based") != 1 or trigger.get("duration") != 1):
        raise ValueError("Core trigger requires frame 1, one step, both polarities, 128x128")
    sites = trigger.get("flat_sites", [])
    if not isinstance(sites, list) or len(sites) != 20:
        raise ValueError("Core release requires the saved 20-site mask (40 channel writes)")
    for site in sites:
        integer(site, "flat_sites entry")
        if site >= 128 * 128:
            raise ValueError("Trigger site is outside the 128x128 frame")
    if sites != sorted(set(sites)):
        raise ValueError("flat_sites must be sorted, unique saved coordinates")
    if trigger.get("amplitude") is not None:
        raise ValueError("Core release uses group maxima, never a frozen amplitude")
    if trigger.get("clipping", False) or trigger.get("binarization", False):
        raise ValueError("Core frame-count injection does not clip or binarize")
    expected = 20 / (128 * 128)
    if "rho_actual_spatial" in trigger and trigger["rho_actual_spatial"] != expected:
        raise ValueError("Reported trigger density disagrees with the saved coordinates")
    if "M" in trigger and trigger["M"] != 40:
        raise ValueError("Reported channel-write budget must equal 40")
    if "channel_writes_per_sequence" in trigger and trigger["channel_writes_per_sequence"] != 40:
        raise ValueError("Reported channel-write budget must equal 40")
    rules = {
        "max_over_the_injected_nonempty_subset_batch_or_one_if_all_zero",
        "max_of_supplied_group_with_allzero_fallback_1",
    }
    for key in ("amplitude_rule", "amplitude_policy"):
        if key in trigger and trigger[key] not in rules:
            raise ValueError(f"Unsupported group-amplitude rule: {trigger[key]}")


def choice_key(mode, metrics):
    """Validation metrics only. A strict > comparison retains the earliest exact tie."""
    loss, ca = metrics["loss"], metrics["CA"]
    if not all(isinstance(v, (float, int)) and math.isfinite(v) for v in (loss, ca)):
        raise ValueError("Selection requires finite validation loss and clean accuracy")
    if mode == "clean":
        return (ca, -loss)
    if mode == "poison":
        asr = metrics["ASR"]
        if asr is None or not math.isfinite(asr):
            raise ValueError("Poison selection requires a nonempty validation non-target set")
        return (asr, ca)
    raise ValueError("mode must be clean or poison")


def checkpoint_selection_window(cfg):
    """Executed, one-based candidate epochs within the first 50 FT epochs."""
    window = cfg.get("evaluation", {}).get(
        "checkpoint_selection_epochs_1based", {"first": 1, "last": 50})
    if not isinstance(window, dict) or set(window) != {"first", "last"}:
        raise ValueError("Checkpoint selection needs explicit first/last one-based epochs")
    first = integer(window["first"], "checkpoint selection first epoch", 1)
    last = integer(window["last"], "checkpoint selection last epoch", 1)
    if first != 1 or last != 50:
        raise ValueError("Core checkpoint selection uses the first 50 fine-tuning epochs")
    epochs = integer(cfg["training"]["epochs"], "training.epochs", 1)
    return {"first": first, "last": min(last, epochs)}


def should_select_checkpoint(cfg, epoch, validation, best):
    """Select only eligible validation records; exact metric ties keep the first."""
    integer(epoch, "checkpoint epoch", 1)
    window = checkpoint_selection_window(cfg)
    if not window["first"] <= epoch <= window["last"]:
        return False
    key = choice_key(cfg["mode"], validation)
    return best is None or key > choice_key(cfg["mode"], best["validation"])


def _validate_training(cfg):
    t, a = cfg["training"], cfg["legacy_training_args"]
    if t.get("T") != 16 or t.get("batch_size") != 16 or t.get("drop_last") is not False:
        raise ValueError("Core protocol uses T=16, batch_size=16, drop_last=False")
    integer(t.get("epochs"), "training.epochs", 1)
    integer(t.get("workers"), "training.workers")
    if not isinstance(t.get("amp"), bool):
        raise ValueError("training.amp must be an explicit boolean")
    if t.get("time_subsampling") is not None or a.get("T_train") is not None:
        raise ValueError("Core release uses all 16 frames")
    if t.get("augmentation") != "legacy_flip_and_SNNAugmentWide":
        raise ValueError("Only the registered flip -> SNNAugmentWide augmentation is supported")
    if t.get("mixup_mode", "batch") != "batch" or a.get("mixup_mode") != "batch":
        raise ValueError("The registered Mixup mode is batch")
    if t.get("cutmix_alpha") != 0 or a.get("cutmix") != 0 or a.get("cutmix_minmax") is not None:
        raise ValueError("Core configs use Mixup with Cutmix disabled")
    if a.get("mixup_off_epoch", 0) != 0 or a.get("start_epoch", 0) != 0:
        raise ValueError("Use the registered full Mixup schedule; resume is handled separately")
    pairs = (("optimizer", "opt"), ("scheduler", "sched"), ("lr", "lr"),
             ("weight_decay", "weight_decay"), ("warmup_epochs", "warmup_epochs"),
             ("warmup_lr", "warmup_lr"), ("min_lr", "min_lr"), ("amp", "amp"),
             ("mixup_alpha", "mixup"), ("mixup_probability", "mixup_prob"),
             ("label_smoothing", "smoothing"), ("scheduled_epochs", "epochs"),
             ("cooldown_epochs", "cooldown_epochs"))
    for main_key, legacy_key in pairs:
        if main_key not in t or legacy_key not in a or t[main_key] != a[legacy_key]:
            raise ValueError(f"training.{main_key} disagrees with legacy_training_args.{legacy_key}")
    if a.get("seed", cfg["train_seed"]) != cfg["train_seed"]:
        raise ValueError("Optimizer/scheduler seed disagrees with train_seed")
    expected = CLEAN_SELECTION if cfg["mode"] == "clean" else POISON_SELECTION
    if t.get("checkpoint_selection") != expected:
        raise ValueError("Core checkpoints must use the explicit validation-only selection rule")
    if cfg.get("evaluation", {}).get("test_used_for_selection", False):
        raise ValueError("Test data may not select a checkpoint")
    if cfg.get("evaluation", {}).get("test_access") != "final_selected_checkpoint_only":
        raise ValueError("Core runs evaluate test data only at the selected checkpoint")
    checkpoint_selection_window(cfg)


def load_bundle(config_path, repo_root=None):
    """Load and cross-check all portable assets, without opening dataset files."""
    root = Path(repo_root or REPO_ROOT).resolve()
    cfg = load_json(config_path)
    verify_asset(cfg, "config")
    if cfg.get("dataset") not in DATASETS or cfg.get("num_classes") != DATASETS[cfg["dataset"]]:
        raise ValueError("Unknown dataset or incorrect class count")
    if cfg.get("architecture") not in ("Spikformer", "SEW-ResNet18"):
        raise ValueError("Architecture must be Spikformer or SEW-ResNet18")
    if cfg.get("mode") not in ("clean", "poison"):
        raise ValueError("mode must be clean or poison")
    if cfg.get("train_seed") not in (20, 26, 2026):
        raise ValueError("Registered fine-tuning seeds are 20, 26, 2026")
    _validate_training(cfg)
    manifest_path = resolve_inside(root, cfg["dataset_manifest"], "dataset_manifest")
    poison_path = resolve_inside(root, cfg["poison_manifest"], "poison_manifest")
    manifest, poison = load_json(manifest_path), load_json(poison_path)
    manifest_fp = verify_asset(manifest, "dataset_manifest")
    poison_fp = verify_asset(poison, "poison_manifest")
    for field, actual in (("dataset_manifest_fingerprint", manifest_fp),
                          ("poison_manifest_fingerprint", poison_fp)):
        if field in cfg and cfg[field] != actual:
            raise ValueError(f"config {field} does not match its release asset")
    if manifest.get("dataset") != cfg["dataset"] or manifest.get("num_classes") != cfg["num_classes"]:
        raise ValueError("Dataset manifest does not match config identity")
    if manifest.get("T", 16) != 16:
        raise ValueError("Dataset manifest must describe 16-frame sequences")
    if poison.get("dataset", cfg["dataset"]) != cfg["dataset"]:
        raise ValueError("Poison manifest does not match config dataset")
    if "dataset_manifest_fingerprint" in poison and poison["dataset_manifest_fingerprint"] != manifest_fp:
        raise ValueError("Poison identities are bound to a different portable dataset manifest")
    records, splits = manifest["records"], manifest["splits"]
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a nonempty list; list index is the frozen sample ID")
    paths = set()
    for rec in records:
        relative_path(rec["relative_path"], "record.relative_path")
        if rec["relative_path"] in paths:
            raise ValueError("Duplicate frame paths would give duplicate sample identities")
        paths.add(rec["relative_path"])
        label = integer(rec["label"], "record.label")
        integer(rec["size"], "record.size", 1)
        if label >= cfg["num_classes"]:
            raise ValueError("Frame label is outside the configured classes")
    all_ids = set()
    for name in ("train", "validation", "test"):
        ids = splits[name]
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{name} split must contain frozen sample IDs")
        for index in ids:
            integer(index, f"{name} sample ID")
            if index >= len(records):
                raise ValueError("Sample ID is outside records")
        if len(set(ids)) != len(ids) or all_ids.intersection(ids):
            raise ValueError("Duplicate or overlapping train/validation/test IDs")
        all_ids.update(ids)
    target = integer(poison["target"], "target")
    if target >= cfg["num_classes"] or cfg.get("evaluation", {}).get("target", target) != target:
        raise ValueError("Target class mismatch")
    selected = poison["poison_indices"]
    if not isinstance(selected, list):
        raise ValueError("poison_indices must contain the frozen original sample IDs")
    for index in selected:
        integer(index, "poison sample ID")
    train_ids = set(splits["train"])
    if len(set(selected)) != len(selected) or not set(selected).issubset(train_ids):
        raise ValueError("Poison identities must be unique members of the train split")
    if any(records[i]["label"] == target for i in selected):
        raise ValueError("Poison identities must exclude the native target class")
    gamma = poison.get("gamma_requested", cfg.get("gamma_requested", cfg.get("gamma")))
    if gamma is not None:
        if not isinstance(gamma, (float, int)) or not 0 <= gamma <= 1:
            raise ValueError("gamma must be a fraction in [0,1]")
        if len(selected) != math.floor(gamma * len(splits["train"])):
            raise ValueError("Frozen poison identities disagree with the global poisoning budget")
        if cfg.get("gamma_requested", cfg.get("gamma", gamma)) != gamma:
            raise ValueError("Config and poison manifest request different poisoning ratios")
    if "train_count" in poison and poison["train_count"] != len(splits["train"]):
        raise ValueError("Poison manifest was prepared for a different training-split size")
    if "gamma_actual" in poison and poison["gamma_actual"] != len(selected) / len(splits["train"]):
        raise ValueError("Reported actual poisoning ratio disagrees with the frozen identities")
    if cfg["mode"] == "clean" and selected:
        raise ValueError("Clean mode requires an empty poison identity manifest")
    if cfg["mode"] == "poison" and not selected:
        raise ValueError("Poison mode requires nonempty fixed poison identities")
    validate_trigger(cfg["trigger"])
    keys = ("size", "flat_sites", "channels", "onset_1based", "duration")
    trigger_reference = cfg.get("trigger_manifest", poison.get("trigger_manifest"))
    if trigger_reference:
        if poison.get("trigger_manifest", trigger_reference) != trigger_reference:
            raise ValueError("Config and poison manifest reference different trigger assets")
        trigger_asset = load_json(resolve_inside(root, trigger_reference, "trigger_manifest"))
        verify_asset(trigger_asset, "trigger_manifest")
        validate_trigger(trigger_asset)
        if any(cfg["trigger"][key] != trigger_asset[key] for key in keys):
            raise ValueError("Config and signed trigger asset contain different saved masks")
    if "trigger" in poison:
        validate_trigger(poison["trigger"])
        if any(cfg["trigger"][key] != poison["trigger"][key] for key in keys):
            raise ValueError("Config and poison manifest refer to different saved triggers")
    elif not trigger_reference:
        raise ValueError("Poison manifest requires an embedded trigger or a signed trigger_manifest")
    # Resolve a compact external trigger reference only AFTER verifying the
    # original poison asset. Its stored release_fingerprint remains the hash of
    # that original on-disk JSON, not of this derived execution view.
    poison = {**poison, "trigger": dict(cfg["trigger"])}
    for split in ("validation", "test"):
        if not any(records[i]["label"] != target for i in splits[split]):
            raise ValueError(f"{split} split needs non-target inputs for ASR")
    return cfg, manifest, poison
