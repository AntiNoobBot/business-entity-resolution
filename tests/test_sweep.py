import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from er_lab import ScoredPair, read_scored_pairs, sweep_thresholds

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "threshold-sweep"


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.truth = {"S1-a": {"S2-x"}, "S1-b": set()}
        self.pairs = [
            ScoredPair("S1-a", "S2-x", 0.9),
            ScoredPair("S1-b", "S2-x", 0.8),
            ScoredPair("S1-b", "S3-noise", 0.5),
            ScoredPair("S1-a", "S2-x", 0.2),
        ]

    def test_grid_deduplicated_and_candidate_metrics_fixed(self):
        result = sweep_thresholds(self.truth, iter(self.pairs), [0.9, 0.5, 1, 0.9, 0.7])
        rows = result["results"]
        self.assertEqual([r["threshold"] for r in rows], [0.5, 0.7, 0.9, 1])
        self.assertEqual(result["best_threshold"], 0.9)
        self.assertEqual([r["candidate_recall"] for r in rows], [1] * 4)
        self.assertEqual([r["candidate_pairs"] for r in rows], [3] * 4)
        self.assertEqual([r["macro_f0_5"] for r in rows], [0.5, 1, 1, 0.5])

    def test_shared_targets_and_order_independence(self):
        shared = sweep_thresholds(self.truth, self.pairs, [0.7], one_owner=False)
        self.assertEqual(shared["results"][0]["false_positives"], 1)
        self.assertEqual(sweep_thresholds(self.truth, self.pairs, [0.7]),
                         sweep_thresholds(self.truth, reversed(self.pairs), [0.7]))

    def test_invalid_grid_and_pairs(self):
        for grid in ([], [-0.1], [float("nan")], [float("inf")], [1.1]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                sweep_thresholds(self.truth, self.pairs, grid)
        for pair in (ScoredPair("S1-unknown", "S2-x", 0.1),
                     ScoredPair("S1-a", "S2-x", float("nan"))):
            with self.assertRaises(ValueError):
                sweep_thresholds(self.truth, [pair], [0.7])
        with self.assertRaises(ValueError):
            sweep_thresholds({}, [], [0.7])

    def test_empty_candidates_still_score_singletons(self):
        result = sweep_thresholds({"S1-a": set()}, [], [0.4])
        self.assertEqual(result["results"][0]["macro_f0_5"], 1)
        self.assertIsNone(result["results"][0]["candidate_recall"])

    def test_parser_validation_and_duplicates(self):
        header = "source1_entity_id\ttarget_entity_id\tscore\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.tsv"
            path.write_text(header + "S1-a\tS2-x\t0.9\nS1-a\tS2-x\t0.2\n")
            self.assertEqual(len(read_scored_pairs(path)), 2)
            for row in ("S1-a\tS1-x\t0.4", "S1-a\tS2-x\tnan",
                        "S1-a\tS2-x\tbad", "S1-a\tS2-x\t1.1",
                        "S1-a\tS2-x", "S1-\tS2-x\t0.4"):
                path.write_text(header + row + "\n")
                with self.subTest(row=row), self.assertRaises(ValueError):
                    read_scored_pairs(path)

    def test_cli_example(self):
        result = subprocess.run(
            [sys.executable, "-m", "er_lab", "sweep", "--truth", str(EXAMPLE / "truth.tsv"),
             "--scores", str(EXAMPLE / "scores.tsv"), "--thresholds", "0.5", "0.7", "0.9"],
            check=True, capture_output=True, text=True)
        output = json.loads(result.stdout)
        self.assertEqual(output["best_threshold"], 0.7)
        self.assertEqual(output["results"][1]["macro_f0_5"], 1)
