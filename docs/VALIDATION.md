# Release validation

Validated on 2026-11-27 with Python 3.10.20 and the versions in [ENVIRONMENT.json](ENVIRONMENT.json).

- All 48 portable configurations and their signed dataset, poison, and trigger assets passed validation.
- All eight registered clean pretrained initializations loaded strictly. Both file and tensor-state SHA-256 values matched the recorded references.
- Spikformer and SEW-ResNet18 completed clean and triggered forward passes on a real DVS128 Gesture input on CPU. Outputs were finite with shape [1,11]; injection addressed 40 entries.
- All six protocol regression tests passed: python -B -m unittest discover -s tests -v.

These are configuration, loading, forward-pass, and protocol checks. They do not constitute a fresh training run or a reproduction of the manuscript's aggregate CA/ASR results. No new training experiment was started, and the original experiment directories were not modified.
