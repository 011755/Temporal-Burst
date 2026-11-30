# Validation

Validation covers configuration and asset integrity, strict checkpoint loading, clean and triggered forward inference, and protocol regression tests. The checks use Python 3.10.20 and the package versions in [ENVIRONMENT.json](ENVIRONMENT.json).

## Runtime and assets: 2026-11-27

- All 48 portable configurations and their fingerprinted dataset, poison, and trigger assets passed validation.
- All eight registered clean pretrained initializations loaded strictly. File and tensor-state SHA-256 values matched the registered references.
- Spikformer and SEW-ResNet18 completed clean and triggered forward passes on a real DVS128 Gesture input on CPU. Outputs were finite with shape `[1, 11]`; trigger injection addressed 40 entries.
- All six protocol regression tests passed.

## Checkpoint selection: 2026-11-30

All 48 configurations passed validation, and all 11 regression tests passed on CPU. The selection checks cover completed epochs 1–50 (epochs 1–5 for N-MNIST), validation ASR followed by CA for Poison-FT, and retention of the earliest epoch on exact ASR/CA ties. Training beyond epoch 50 does not expand the selection window.

Run the regression suite from the repository root:

```bash
python -B -m unittest discover -s tests -v
```
