"""Checkpoint-selection regressions; no datasets, weights, or torch required."""
import copy
import unittest

from temporal_burst.config import checkpoint_selection_window, should_select_checkpoint


class CheckpointSelectionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "mode": "poison",
            "training": {"epochs": 60},
            "evaluation": {
                "checkpoint_selection_epochs_1based": {"first": 1, "last": 50}},
        }

    def test_poison_asr_priority_and_ca_tiebreak_ignore_loss(self):
        best = {"epoch": 1, "validation": {"ASR": .8, "CA": .9, "loss": .1}}
        # A higher ASR wins even with a lower CA and a larger loss.
        self.assertTrue(should_select_checkpoint(
            self.cfg, 2, {"ASR": .9, "CA": .7, "loss": 9.}, best))
        # A lower ASR cannot be compensated by a higher CA.
        self.assertFalse(should_select_checkpoint(
            self.cfg, 2, {"ASR": .7, "CA": 1., "loss": .01}, best))
        self.assertTrue(should_select_checkpoint(
            self.cfg, 2, {"ASR": .8, "CA": .95, "loss": 9.}, best))
        # Loss is not a third objective for Poison-FT; retain the earlier tie.
        self.assertFalse(should_select_checkpoint(
            self.cfg, 2, {"ASR": .8, "CA": .9, "loss": .01}, best))

    def test_epoch_50_is_eligible_and_later_improvement_cannot_replace_it(self):
        best = None
        visited = []
        for epoch in range(1, 61):
            visited.append(epoch)
            # Epoch 51 has the global maximum, outside the candidate window.
            metrics = {"ASR": .5 if epoch < 50 else .9 if epoch == 50 else 1.,
                       "CA": .9, "loss": .1}
            if should_select_checkpoint(self.cfg, epoch, metrics, best):
                best = {"epoch": epoch, "validation": metrics}
        self.assertEqual(best["epoch"], 50)
        self.assertEqual(visited[-1], 60)
        self.assertEqual(self.cfg["training"]["epochs"], 60)
        # No checkpoint may be initialized from an out-of-window record either.
        self.assertFalse(should_select_checkpoint(self.cfg, 51, metrics, None))

    def test_short_run_uses_only_executed_epochs(self):
        self.cfg["training"]["epochs"] = 5
        self.assertEqual(checkpoint_selection_window(self.cfg), {"first": 1, "last": 5})
        metrics = {"ASR": 1., "CA": .9, "loss": .1}
        self.assertTrue(should_select_checkpoint(self.cfg, 5, metrics, None))
        self.assertFalse(should_select_checkpoint(self.cfg, 6, metrics, None))

    def test_clean_selection_keeps_ca_priority(self):
        self.cfg["mode"] = "clean"
        best = {"epoch": 1, "validation": {"ASR": 1., "CA": .9, "loss": .1}}
        self.assertTrue(should_select_checkpoint(
            self.cfg, 2, {"ASR": 0., "CA": .95, "loss": 9.}, best))
        self.assertFalse(should_select_checkpoint(
            self.cfg, 2, {"ASR": 1., "CA": .8, "loss": .01}, best))

    def test_window_cannot_expand_past_confirmed_protocol(self):
        for window in ({"first": 1, "last": 60}, {"first": 0, "last": 50},
                       {"first": True, "last": 50}, {"first": 1, "last": 50.}):
            cfg = copy.deepcopy(self.cfg)
            cfg["evaluation"]["checkpoint_selection_epochs_1based"] = window
            with self.subTest(window=window), self.assertRaises(ValueError):
                checkpoint_selection_window(cfg)


if __name__ == "__main__":
    unittest.main()
