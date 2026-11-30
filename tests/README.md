# Regression tests

Run the suite from the repository root:

```bash
python -B -m unittest discover -s tests -v
```

The tests cover source-batch grouping, fixed sample identities, asset integrity, addressed-write semantics, and checkpoint-selection priorities and epoch bounds. They use synthetic inputs and run without external datasets or checkpoint files.
