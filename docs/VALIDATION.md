# Release validation

Validated on 2026-11-27 with Python 3.10.20 and the versions in [ENVIRONMENT.json](ENVIRONMENT.json).

- All 48 portable configurations and their signed dataset, poison, and trigger assets passed validation.
- All eight registered clean pretrained initializations loaded strictly. Both file and tensor-state SHA-256 values matched the recorded references.
- Spikformer and SEW-ResNet18 completed clean and triggered forward passes on a real DVS128 Gesture input on CPU. Outputs were finite with shape [1,11]; injection addressed 40 entries.
- All six protocol regression tests passed: python -B -m unittest discover -s tests -v.

These are configuration, loading, forward-pass, and protocol checks. They do not constitute a fresh training run or a reproduction of the manuscript's aggregate CA/ASR results. No new training experiment was started, and the original experiment directories were not modified.

## Checkpoint-selection update: 2026-11-30

All 48 configurations passed validation, and all 11 protocol regression tests passed on CPU with GPU access disabled. The checks cover checkpoint selection within the first 50 fine-tuning epochs (epochs 1--5 for N-MNIST), Poison-FT validation ASR followed by CA, and retention of the earliest epoch on exact ASR/CA ties. Training beyond epoch 50 does not expand the selection window. No training was run, no new manuscript results were produced, and the original experiment directories were not modified.
