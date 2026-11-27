"""Run with: python -m unittest discover -s tests -v

These checks use input groups with deliberately different maxima to distinguish
the stated protocol from whole-batch amplitude calculation or non-target
repacking. They do not train a model or assert the paper's reported accuracy.
"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from temporal_burst.config import fingerprint, load_bundle, verify_asset
from temporal_burst.engine import evaluate
from temporal_burst.trigger import trigger_batch


ROOT = Path(__file__).resolve().parents[1]


class CountFrames(Dataset):
    """Two source batches: 16 inputs followed by an incomplete batch of two."""
    def __init__(self, all_first_batch_target=False):
        self.ids = list(range(18))
        self.records = [
            {"label": 0 if (i < 16 if all_first_batch_target else i in (0, 16)) else 1}
            for i in self.ids
        ]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        x = torch.zeros(16, 2, 128, 128)
        # Store activity in a later frame, outside the saved trigger support.
        # The very large target-class values must not set the ASR amplitude.
        value = 1000 if index == 0 else 2000 if index == 16 else 7 if index == 17 else 3
        x[15, 1, 0, 0] = value
        return x, self.records[index]["label"], index, False


class TemporalMeanReadout(nn.Module):
    """An analytic classifier whose decision exposes the supplied group maximum.

    It receives all 16 frames through the evaluation interface. The model owns
    its readout; the evaluator must not truncate the input to a trigger window.
    """
    def __init__(self, site):
        super().__init__()
        self.row, self.column = divmod(site, 128)
        self.received_steps = []

    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != 16:
            raise AssertionError("Evaluation must supply the full 16-step input")
        self.received_steps.append(x.shape[1])
        mean = x[:, :, 0, self.row, self.column].mean(dim=1)
        # A first-step amplitude of 3 predicts class 1; 7 predicts target 0.
        return torch.stack((mean - 5 / 16, torch.zeros_like(mean)), dim=1)


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        path = ROOT / "manifests" / "triggers" / "temporal_burst_20sites.json"
        cls.trigger = json.loads(path.read_text(encoding="utf-8"))
        verify_asset(cls.trigger, "test trigger asset")

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_training_subgroup_ignores_unselected_large_values(self):
        original = torch.zeros(3, 16, 2, 128, 128)
        original[0, 15, 0, 1, 1] = 1000  # Unselected clean companion.
        original[1, 12, 1, 3, 3] = 7
        original[2, 8, 0, 4, 4] = 11
        before = original.clone()
        flags = torch.tensor([False, True, True])
        triggered, budget = trigger_batch(original[flags], self.trigger, with_budget=True)
        self.assertEqual(budget["amplitude"], 11)
        self.assertEqual(budget["addressed_entries"], 2 * 40)
        self.assertTrue(torch.equal(original, before), "Injection changed the supplied original batch")

        # Oracle: exactly the saved 20 spatial locations in both channels at
        # frame 1 change; all later frames, including their maxima, are retained.
        expected = before[flags].clone()
        for site in self.trigger["flat_sites"]:
            row, column = divmod(site, 128)
            expected[:, 0, :, row, column] = 11
        self.assertTrue(torch.equal(triggered, expected))
        self.assertTrue(torch.equal(triggered[:, 1:], before[flags][:, 1:]))

    def test_evaluation_keeps_original_16_plus_2_groups(self):
        data = DataLoader(CountFrames(), batch_size=16, shuffle=False, drop_last=False)
        model = TemporalMeanReadout(self.trigger["flat_sites"][0])
        result = evaluate(model, data, torch.device("cpu"), self.trigger, target=0)
        # First group's non-target maximum is 3; second group's is 7. Using
        # the target maxima or repacking all 16 non-target inputs gives 16/16,
        # while the required original source groups give exactly 1/16.
        self.assertEqual(result["ASR_successes"], 1)
        self.assertEqual(result["ASR_denominator_non_target"], 16)
        self.assertEqual(result["ASR"], 1 / 16)
        self.assertEqual(result["CA_correct"], 16)
        self.assertEqual(result["CA_total"], 18)
        self.assertEqual(result["CA"], 16 / 18)
        self.assertEqual(result["source_batch_count"], 2)
        self.assertEqual(result["trigger_amplitude_min"], 3)
        self.assertEqual(result["trigger_amplitude_max"], 7)
        self.assertEqual(model.received_steps, [16, 16, 16, 16])

    def test_empty_non_target_source_group_is_skipped(self):
        data = DataLoader(CountFrames(all_first_batch_target=True), batch_size=16,
                          shuffle=False, drop_last=False)
        model = TemporalMeanReadout(self.trigger["flat_sites"][0])
        result = evaluate(model, data, torch.device("cpu"), self.trigger, target=0)
        self.assertEqual(result["source_batch_count"], 2)
        self.assertEqual(result["ASR_denominator_non_target"], 2)
        # The final pair has amplitudes 2000 and 7, both non-target in this case.
        self.assertEqual(result["ASR_successes"], 2)
        self.assertEqual(model.received_steps, [16, 16, 16])

    def test_empty_group_rejected_and_all_zero_group_uses_one(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            trigger_batch(torch.empty(0, 16, 2, 128, 128), self.trigger)
        clean = torch.zeros(1, 16, 2, 128, 128)
        triggered, budget = trigger_batch(clean, self.trigger, with_budget=True)
        self.assertEqual(budget["amplitude"], 1)
        self.assertEqual(budget["addressed_entries"], 40)
        self.assertEqual(torch.count_nonzero(triggered).item(), 40)
        self.assertEqual(triggered.max().item(), 1)
        self.assertEqual(torch.count_nonzero(clean).item(), 0)

    def test_addressed_writes_include_an_unchanged_entry(self):
        clean = torch.zeros(1, 16, 2, 128, 128)
        row, column = divmod(self.trigger["flat_sites"][0], 128)
        clean[0, 0, 0, row, column] = 1
        _, budget = trigger_batch(clean, self.trigger, with_budget=True)
        self.assertEqual(budget["addressed_entries"], 40)
        self.assertEqual(budget["changed_entries"], 39)

    def test_signed_assets_reject_tampering_and_native_target_poison(self):
        config_path = ROOT / "configs" / "dvs128__Spikformer__seed2026__ft__poison.json"
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        cfg.update(dataset_manifest="dataset.json", poison_manifest="poison.json",
                   trigger_manifest="trigger.json", gamma=0.25, gamma_requested=0.25)
        # This bundle has its own small manifest, independent of the real data.
        cfg.pop("dataset_manifest_fingerprint", None)
        cfg.pop("poison_manifest_fingerprint", None)
        manifest = {
            "dataset": "dvs128", "num_classes": 11, "T": 16,
            "records": [{"relative_path": f"{i}.npz", "label": 0 if i == 1 else 1,
                         "size": 1} for i in range(6)],
            "splits": {"train": [0, 1, 2, 3], "validation": [4], "test": [5]},
        }
        poison = {
            "dataset": "dvs128", "target": 0, "poison_indices": [0],
            "gamma_requested": 0.25, "gamma_actual": 0.25, "train_count": 4,
            "trigger_manifest": "trigger.json",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def save(name, value):
                value = copy.deepcopy(value)
                value["release_fingerprint"] = fingerprint(value)
                (root / name).write_text(json.dumps(value), encoding="utf-8")

            save("config.json", cfg)
            save("dataset.json", manifest)
            save("trigger.json", self.trigger)
            save("poison.json", poison)
            _, _, resolved = load_bundle(root / "config.json", repo_root=root)
            self.assertEqual(resolved["poison_indices"], [0])

            tampered = json.loads((root / "poison.json").read_text(encoding="utf-8"))
            tampered["poison_indices"] = [1]
            (root / "poison.json").write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "release_fingerprint"):
                load_bundle(root / "config.json", repo_root=root)

            # Even correctly re-hashing a changed asset cannot make a native
            # target example eligible for dirty-label poisoning.
            poison["poison_indices"] = [1]
            save("poison.json", poison)
            with self.assertRaisesRegex(ValueError, "exclude the native target"):
                load_bundle(root / "config.json", repo_root=root)


if __name__ == "__main__":
    unittest.main()
