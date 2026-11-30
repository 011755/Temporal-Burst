# Temporal Burst: Sparse Single-Step Backdoors in Spiking Neural Networks

This repository provides the **core Temporal Burst attack, clean and poisoned fine-tuning, and clean-accuracy/attack-success evaluation** for four event-based datasets and two SNN architectures. Temporal Burst overwrites 20 saved spatial locations in both polarity channels at one processed time step: **40 channel writes in frame 1 of 16**.

The release includes 48 run configurations: four datasets × Spikformer/SEW-ResNet18 × three fine-tuning seeds (`20`, `26`, `2026`) × clean/poison roles. Dataset splits, poison identities, and trigger coordinates are saved as portable manifests. Baseline comparisons, mechanism studies, and defense experiments are outside this core release. Configuration and checkpoint provenance is documented in [docs/PROVENANCE.md](docs/PROVENANCE.md).

## Coverage

Both architectures support every dataset below. Counts refer to the frozen manifests supplied with this release.

| Configuration dataset ID | Dataset | Classes | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: | ---: |
| `cifar10dvs` | CIFAR10-DVS | 10 | 8,100 | 900 | 1,000 |
| `dvs128` | DVS128 Gesture | 11 | 1,020 | 156 | 288 |
| `n_caltech101` | N-Caltech101 | 101 | 7,052 | 834 | 823 |
| `n_mnist` | N-MNIST | 10 | 53,994 | 6,006 | 10,000 |

Configuration names follow `DATASET__ARCHITECTURE__seedSEED__ft__ROLE.json`, where architecture is `Spikformer` or `SEW-ResNet18`, and role is `clean` or `poison`.

Checkpoint selection uses completed epochs 1–50, or epochs 1–5 for N-MNIST. Most profiles train for 50 epochs; the seed-2026 Spikformer profiles for DVS128 Gesture and N-Caltech101 include 10 additional cooldown epochs outside the selection window. N-MNIST trains for five epochs with a ten-epoch scheduler horizon. Complete schedules are recorded in `configs/`.

## Installation

The experiment environment uses Python **3.10.20**, PyTorch **2.5.1+cu121**, Torchvision **0.20.1+cu121**, SpikingJelly **0.0.0.0.14**, timm **0.6.12**, NumPy **2.2.6**, and einops **0.8.2**. Recorded Pillow/SciPy versions are also pinned in `requirements.txt`; the portable version record is [docs/ENVIRONMENT.json](docs/ENVIRONMENT.json).

Use Python 3.10 and run the commands below from the repository root. Install PyTorch and Torchvision from the official CUDA 12.1 wheel index, then install the core dependencies and this checkout:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`. CUDA training requires a compatible NVIDIA driver. The models use the **PyTorch spiking backend**; CuPy and a separately installed CUDA compiler toolkit are unnecessary for this implementation.

Use the editable source checkout: the runtime resolves the bundled `configs/`, `manifests/`, and `third_party/` directories relative to it. Keep those directories with the Python package. Help and manifest validation can also run directly from the repository root without importing PyTorch:

```bash
python -m temporal_burst --help
python -m temporal_burst train --help
python -m temporal_burst evaluate --help
python -m temporal_burst validate --help
```

## Data and pretrained initialization

Data and model weight files are external to this source repository. Obtain the datasets from their original providers and prepare the corresponding **16-bin, equal-event-count ON/OFF frame caches**. Each referenced `.npz` file must contain a finite, nonnegative `frames` array with shape `[16, 2, H, W]`. The loader converts it to float32 and resizes spatial dimensions to `128 × 128` using bilinear interpolation with antialiasing when needed; it does not binarize, clip, or normalize the event counts.

`--data-root` is the directory against which each manifest's `records[].relative_path` is resolved. For example:

| Dataset | Example path beneath `--data-root` |
| --- | --- |
| CIFAR10-DVS | `airplane/cifar10_airplane_0.npz` |
| DVS128 Gesture | `train/0/user01_fluorescent_0.npz` |
| N-Caltech101 | `BACKGROUND_Google/image_0001.npz` |
| N-MNIST | `train/0/00002.npz` |

Use the labels and sample ordering in `manifests/datasets/*.json`; do not derive them again from directory names or replace the saved splits. `validate --validate-data` checks that all referenced files exist and have the recorded byte sizes.

Fine-tuning uses a registered clean pretrained checkpoint; see [checkpoint requests and setup](docs/PRETRAINED_CHECKPOINTS.md). [manifests/checkpoints.csv](manifests/checkpoints.csv) identifies the eight parent initializations by dataset, architecture, filename, and recorded file/state hashes. Supply the corresponding file through `--pretrained`; the loader checks model compatibility and the registered initialization state. Each parent is shared by the clean/poison configurations and three fine-tuning seeds for its dataset–architecture pair.

## Validate, fine-tune, and evaluate

The following examples use the **DVS128 Gesture / Spikformer / seed 20** profiles. Replace the data and checkpoint paths with your local files. Commands run from the repository root.

Check the configuration and manifests without opening data files:

```bash
python -m temporal_burst validate \
  --config configs/dvs128__Spikformer__seed20__ft__poison.json
```

Also verify the referenced frame files:

```bash
python -m temporal_burst validate \
  --config configs/dvs128__Spikformer__seed20__ft__poison.json \
  --data-root /path/to/dvs128/frames_number_16_split_by_number \
  --validate-data
```

Clean fine-tuning:

```bash
python -m temporal_burst train \
  --config configs/dvs128__Spikformer__seed20__ft__clean.json \
  --data-root /path/to/dvs128/frames_number_16_split_by_number \
  --pretrained /path/to/dvs128/Spikformer/checkpoint_209.pth \
  --output runs/dvs128_spikformer_seed20_clean \
  --device cuda:0
```

Temporal Burst poisoned fine-tuning, starting from the same clean parent:

```bash
python -m temporal_burst train \
  --config configs/dvs128__Spikformer__seed20__ft__poison.json \
  --data-root /path/to/dvs128/frames_number_16_split_by_number \
  --pretrained /path/to/dvs128/Spikformer/checkpoint_209.pth \
  --output runs/dvs128_spikformer_seed20_poison \
  --device cuda:0
```

Evaluate CA and ASR from one saved checkpoint:

```bash
python -m temporal_burst evaluate \
  --config configs/dvs128__Spikformer__seed20__ft__poison.json \
  --data-root /path/to/dvs128/frames_number_16_split_by_number \
  --checkpoint runs/dvs128_spikformer_seed20_poison/selected.pth \
  --split test \
  --output runs/dvs128_spikformer_seed20_poison/rechecked_test.json \
  --device cuda:0
```

Use the matching dataset/architecture/seed/role configuration when evaluating a release checkpoint. For another supported combination, select its configuration and supply its data root and registered parent checkpoint. To resume an interrupted run, repeat its original training command with `--resume`; the runtime uses `last.pth` in the same output directory and checks asset/source consistency. A new run requires an empty output directory.

The CLI also exposes `--from-scratch` for a separate clean initialization experiment. The core fine-tuning workflow above uses `--pretrained`.

## Protocol and metrics

- **Poisoning:** the provided poisoned profiles use target class `0` and fixed non-target training identities. The nominal 10% budget counts selected original identities against the entire training split, before augmentation or Mixup. Clean profiles have an empty poison set.
- **Trigger:** the authoritative saved coordinates are in `manifests/triggers/temporal_burst_20sites.json`. Both polarity entries at each of 20 locations are overwritten in frame 1. Channel-write counts describe addressed entries, including assignments that leave the original value unchanged.
- **Amplitude:** the overwrite value is the maximum across the supplied group and all its frames, with fallback `1` for an all-zero group. Training uses only the selected poisoned samples in the current batch. ASR evaluation removes true target-class samples from each original batch **without repacking**, then computes the maximum over that non-target group. This offline processed-frame protocol uses full sequences; changing grouping, ordering, or batch size can change a sample's amplitude.
- **Training order:** trigger injection and target relabeling precede the configured horizontal flip, `SNNAugmentWide`, and batch Mixup. Training uses all 16 frames, batch size 16, and keeps the final incomplete batch.
- **Selection:** candidates are completed fine-tuning epochs 1–50 (one based), limited to epochs 1–5 for the five-epoch N-MNIST profiles. Cooldown epochs after epoch 50 are excluded. Poisoned runs maximize validation ASR, then validation CA; exact ties retain the earliest epoch. Clean runs maximize validation CA, then minimize validation loss, with exact ties retaining the earliest epoch. Test metrics do not enter selection. CA and ASR are evaluated from the same selected checkpoint.
- **Metrics:** CA covers every clean input; ASR covers only originally non-target inputs after trigger injection. Metrics JSON stores both rates as **fractions in `[0, 1]`**; multiply by 100 for percentages. Correct/success counts, denominators, amplitude ranges, and the evaluation partition hash are also recorded.

## Run outputs

Each training run writes the following files to its output directory:

| Output | Contents |
| --- | --- |
| `config.json`, `trigger.json` | The configuration and saved trigger used for the run |
| `provenance.json` | Initialization hashes, model settings, source hashes, dependency versions, and asset fingerprints |
| `epochs.json`, `epochs.csv` | Per-epoch training and validation metrics |
| `selected.pth`, `selected_validation.json` | Validation-selected weights and selection metadata |
| `last.pth` | Training, optimizer, scheduler, scaler, and RNG state for resume |
| `checkpoint_epoch_*.pth` | Per-epoch weights when enabled by the profile |
| `metrics.json`, `status.json` | Selected-checkpoint test metrics and run status |

Portable JSON assets contain canonical SHA-256 fingerprints. The validator checks configuration, dataset, poison, and trigger consistency before execution. See [docs/PROVENANCE.md](docs/PROVENANCE.md) for configuration and asset sources, the checkpoint-selection protocol, and the fingerprint format. Run outputs record the selected epoch, validation metrics, and final CA/ASR evaluation.

## Repository layout

```text
temporal_burst/             Core trigger, data/model adapters, training, evaluation, CLI
configs/                   48 clean/poison fine-tuning profiles
manifests/datasets/        Frozen samples, labels, relative frame paths, and splits
manifests/poisoning/       Saved clean/poison identities
manifests/triggers/        Saved 20-site Temporal Burst mask
manifests/checkpoints.csv Eight external clean pretrained initializations
third_party/spikformer/   Dataset-specific model and augmentation implementations
third_party/licenses/     Retained third-party license texts
docs/PROVENANCE.md         Configuration and asset provenance
```

## License and acknowledgments

The Temporal Burst core code is available under the [MIT License](LICENSE), copyright 2026 Temporal Burst Authors. The adapted Spikformer implementation retains **copyright 2022 Zhaokun Zhou** and its MIT license. Torchvision-derived augmentation portions retain the applicable BSD-3-Clause terms. SpikingJelly is installed as a dependency; version `0.0.0.0.14` is released under **Open-Intelligence Open Source License V1.0**. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for component mappings and upstream sources. Dataset and externally supplied checkpoint rights remain with their respective providers.
