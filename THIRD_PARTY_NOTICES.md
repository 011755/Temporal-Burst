# Third-party sources and licenses

The newly organized code under `temporal_burst/` is licensed under the repository's [MIT License](LICENSE), copyright 2026 Temporal Burst Authors. The following notices identify third-party implementations retained or used by this release; the project license does not replace their applicable terms.

## Vendored Spikformer model and augmentation

| Files | Source and role | License |
| --- | --- | --- |
| `third_party/spikformer/{cifar10dvs,dvs128,n_caltech101,n_mnist}/model.py` | Dataset-specific adaptations of the Spikformer event-frame implementation | MIT, copyright 2022 Zhaokun Zhou |
| `third_party/spikformer/{cifar10dvs,dvs128,n_caltech101,n_mnist}/autoaugment.py` | Spikformer's event-frame `SNNAugmentWide` and augmentation helpers, containing Torchvision-derived AutoAugment code | Spikformer MIT; retain the Torchvision BSD-3-Clause terms for the derived portions |

Upstream project: [ZK-Zhou/spikformer](https://github.com/ZK-Zhou/spikformer). The source comparison used commit [`621268981827af47aa666c1b5f774de4281d90ad`](https://github.com/ZK-Zhou/spikformer/tree/621268981827af47aa666c1b5f774de4281d90ad), particularly `cifar10dvs/model.py` and `cifar10dvs/autoaugment.py`.

The retained model adaptations use the PyTorch spiking backend in place of the upstream CuPy backend, preserve the dataset-specific class handling and attention-cache additions in the source snapshot, and include legacy `pretrained_cfg` compatibility. The core model adapter constructs the configured number of output classes explicitly. Vendored files retain their source implementations; this repository's runtime imports them without importing legacy training entry points.

The copied license is [third_party/licenses/Spikformer-MIT.txt](third_party/licenses/Spikformer-MIT.txt). The full notice includes **Copyright (c) 2022 Zhaokun Zhou**.

Torchvision source: [pytorch/vision](https://github.com/pytorch/vision), including its [AutoAugment implementation](https://github.com/pytorch/vision/blob/v0.20.1/torchvision/transforms/autoaugment.py). The applicable BSD-3-Clause notice, copyright **Soumith Chintala 2016**, is retained in [third_party/licenses/Torchvision-BSD-3-Clause.txt](third_party/licenses/Torchvision-BSD-3-Clause.txt).

## SpikingJelly dependency and SEW-ResNet18

[SpikingJelly](https://github.com/fangwei123456/spikingjelly) is installed as an external dependency, version **0.0.0.0.14**. This version's upstream [LICENSE](https://github.com/fangwei123456/spikingjelly/blob/0.0.0.0.14/LICENSE) is **Open-Intelligence Open Source License V1.0**. The current upstream branch's license should not be substituted for the license of this pinned version.

Spikformer uses the installed `spikingjelly.clock_driven` neuron API. SEW-ResNet18 is imported from `spikingjelly.activation_based.model.sew_resnet`, with the core adapter configuring the two-channel input convolution, class count, multi-step PyTorch backend, and temporal-mean output. SpikingJelly library source is not vendored in this release.

## Other installed dependencies

PyTorch, Torchvision, timm, NumPy, and einops are installed through their respective package distributions and remain subject to their own licenses. Their source distributions are not copied into this repository. The run provenance records the installed core package versions.

## Dataset and checkpoint assets

Dataset manifests contain sample identities, labels, relative file references, and split metadata; the event recordings/frame caches are supplied separately by the user. The checkpoint manifest records external pretrained initialization metadata; the weight files are not bundled. Dataset and checkpoint rights remain with their respective providers.
