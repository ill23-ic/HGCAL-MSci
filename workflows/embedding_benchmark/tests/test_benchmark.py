"""CPU regression checks, including a full three-way split and isolated smoke."""

import contextlib
import csv
import gzip
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark
import numpy as np
import torch
from data import PADDING, parse_event, scan_dataset, split_files
from io_utils import read_manifest
from metrics import (
    build_linkage,
    cut_tree,
    event_metrics,
    match_showers,
    normalize,
    roc_auc,
    sample_pairs,
)
from models import Encoder, ModelConfig, infonce, knn


def record(identity, labels):
    x = [100 * y + i if y >= 0 else 17 for i, y in enumerate(labels)]
    return {
        "run": 1,
        "luminosityBlock": 1,
        "event": identity,
        "layer_clusters": {
            "x": x,
            "y": [i / 2 for i in range(len(x))],
            "z": [350] * len(x),
            "E": [1 + i / 5 for i in range(len(x))],
            "gen_idx": labels,
        },
    }


def make_fixture(data):
    sample = data / "sample"
    sample.mkdir(parents=True)
    for i in range(6):
        with gzip.open(sample / f"{i}.jsonl.gz", "wt") as stream:
            for j in range(3):
                stream.write(
                    json.dumps(record(i * 10 + j, [0] * 6 + [1] * 6 + [-1, -1])) + "\n"
                )


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_perfect_clustering_and_matching(self):
        truth = np.array([0, 0, 1, 1])
        tree = build_linkage(normalize([[1, 0], [1, 0], [-1, 0], [-1, 0]]))
        reco = cut_tree(tree, 4, 0.05, 1)
        result = event_metrics(reco, truth, np.ones(4), 0.7, 0.5)
        for name in (
            "ari",
            "pair_precision",
            "pair_recall",
            "matching_efficiency",
            "matching_purity",
        ):
            self.assertEqual(result[name], 1)
        self.assertEqual(result["matched_showers"], 2)

    def test_merged_split_and_noise(self):
        truth = np.array([0, 0, 1, 1])
        merged = event_metrics(np.zeros(4, dtype=int), truth, np.ones(4), 0.7, 0.5)
        self.assertEqual(merged["ari"], 0)
        self.assertEqual(merged["pair_precision"], 1 / 3)
        self.assertEqual(merged["pair_recall"], 1)
        self.assertEqual(merged["matching_efficiency"], 0.5)
        self.assertEqual(merged["matching_purity"], 1)
        self.assertEqual(merged["legacy_70pct_truth_efficiency"], 1)
        self.assertEqual(merged["legacy_squared_energy_purity"], 0)
        split = event_metrics(
            np.arange(4), truth, np.array([3.0, 1.0, 1.0, 1.0]), 0.7, 0.5
        )
        self.assertEqual(split["matched_showers"], 1)
        self.assertEqual(split["matching_efficiency"], 0.5)
        self.assertEqual(split["matching_purity"], 0.25)
        self.assertEqual(split["pair_recall"], 0)
        self.assertIsNone(split["pair_precision"])
        noise = event_metrics(np.full(4, -1), truth, np.ones(4), 0.7, 0.5)
        self.assertEqual(noise["pair_reco"], 0)
        self.assertEqual(noise["ari"], 0)
        # Maximize match count before shared energy, even if a single edge is heavier.
        count, shared = match_showers(
            np.array([[8.0, 4.0], [4.0, 0.0]]),
            np.array([12.0, 4.0]),
            np.array([12.0, 4.0]),
            0.3,
            0.3,
        )
        self.assertEqual((count, shared), (2, 8.0))

    def test_unknown_singleton_empty_and_zero_embeddings(self):
        all_unknown = event_metrics(
            np.array([0, 0]), np.array([-1, -1]), np.array([3.0, 2.0]), 0.7, 0.5
        )
        for name in (
            "ari",
            "pair_precision",
            "pair_recall",
            "matching_efficiency",
            "matching_purity",
        ):
            self.assertIsNone(all_unknown[name])
        self.assertEqual(all_unknown["reco_all"], 1)
        self.assertEqual(all_unknown["reco_labelled"], 0)
        self.assertEqual(all_unknown["unknown_lc_energy"], 5)
        mixed = event_metrics(
            np.array([0, 0, 0, 1]),
            np.array([0, 0, -1, -1]),
            np.array([1.0, 1.0, 100.0, 30.0]),
            0.7,
            0.5,
        )
        self.assertEqual(mixed["matched_showers"], 1)
        self.assertEqual(mixed["reco_unknown_only"], 1)
        self.assertEqual(mixed["clustered_unknown_lc_energy"], 130)
        singleton = cut_tree(None, 1, 0.05, 2)
        self.assertEqual(singleton.tolist(), [-1])
        self.assertIsNone(
            event_metrics(singleton, np.array([0]), np.array([1.0]), 0.7, 0.5)["ari"]
        )
        empty = np.empty(0, dtype=int)
        self.assertEqual(event_metrics(empty, empty, empty, 0.7, 0.5)["reco_all"], 0)
        link = build_linkage(normalize([[0.0, 0.0], [1.0, 0.0]]))
        self.assertEqual(link[0, 2], 1.0)

    def test_pair_sampling_and_auc(self):
        labels = np.array([0, -1, 1, 0, 1, 2, 2])
        pos, neg = sample_pairs(labels, 100, 42)
        self.assertEqual((len(pos), len(neg)), (3, 12))
        for pairs, positive in ((pos, True), (neg, False)):
            self.assertEqual(len({tuple(sorted(pair)) for pair in pairs}), len(pairs))
            self.assertTrue((labels[pairs] >= 0).all())
            self.assertTrue(
                ((labels[pairs[:, 0]] == labels[pairs[:, 1]]) == positive).all()
            )
        for a, b in zip(sample_pairs(labels, 2, 42), sample_pairs(labels, 2, 42)):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(roc_auc(np.array([1.0, 1.0]), np.array([-1.0, 0.0])), 1)
        self.assertEqual(roc_auc(np.array([1.0]), np.array([1.0])), 0.5)
        self.assertIsNone(roc_auc(np.array([1.0]), np.empty(0)))

    def test_lc_selection_is_label_blind_and_features_are_shared(self):
        first = record(1, [0, 0, 1, 1, -1, -1])
        second = json.loads(json.dumps(first))
        second["layer_clusters"]["gen_idx"] = [1, -1, 3, 9, 8, 7]
        a, ia = parse_event(first, 4, 42)
        b, ib = parse_event(second, 4, 42)
        np.testing.assert_array_equal(ia, ib)
        np.testing.assert_array_equal(a.features, b.features)
        all_nodes, indices = parse_event(first, 0, 42)
        np.testing.assert_array_equal(indices, np.arange(6))
        np.testing.assert_allclose(all_nodes.features[:, 3], np.log1p(all_nodes.energy))
        np.testing.assert_allclose(
            all_nodes.features[:, 0], np.array(first["layer_clusters"]["x"]) / 300
        )
        self.assertEqual((all_nodes.labels == -1).sum(), 2)

    def test_infonce_original_reduction_and_zero_gradient(self):
        z = torch.tensor(
            [
                [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
                [[1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [1.0, 1.0]],
            ],
            requires_grad=True,
        )
        labels = torch.tensor([[0, 0, 1, -1], [0, 1, 2, PADDING]])
        loss = infonce(z, labels)
        torch.testing.assert_close(
            loss,
            torch.tensor(np.logaddexp(10.0, 0.0) / 2 - 5, dtype=torch.float32),
            atol=1e-6,
            rtol=1e-5,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(z.grad[0, 3].count_nonzero(), 0)
        self.assertEqual(z.grad[1].count_nonzero(), 0)
        bare = torch.randn(1, 3, 3, requires_grad=True)
        zero = infonce(bare, torch.tensor([[1, 2, -1]]))
        zero.backward()
        self.assertEqual(zero.item(), 0)
        self.assertEqual(bare.grad.count_nonzero(), 0)

    def test_event_isolation_padding_and_dynamic_knn(self):
        torch.manual_seed(42)
        features = torch.randn(3, 4, 4)
        padding = torch.tensor(
            [
                [False, False, False, False],
                [False, True, True, True],
                [True, True, True, True],
            ]
        )
        modified = features.clone()
        modified[1:] *= -30
        with torch.no_grad():
            for kind in ("transformer", "edgeconv"):
                model = Encoder(ModelConfig(kind)).eval()
                original = model(features, padding)
                altered = model(modified, padding)
                torch.testing.assert_close(original[0], altered[0])
                torch.testing.assert_close(
                    original[0], model(features[:1], padding[:1])[0]
                )
                self.assertTrue(torch.isfinite(original).all())
                self.assertEqual(original[padding].count_nonzero(), 0)
                # A real LC with unknown truth is represented in the encoder just like any other LC.
                unknown_altered = features.clone()
                unknown_altered[0, 3] += 100
                self.assertFalse(
                    torch.allclose(
                        original[0, :3], model(unknown_altered, padding)[0, :3]
                    )
                )
        graph = torch.tensor([[[0.0], [1.0], [4.0]], [[9.0], [8.0], [7.0]]])
        mask = torch.tensor([[False, False, False], [False, True, True]])
        edges, valid = knn(graph, mask, 24)
        self.assertEqual(valid[0].sum(), 6)
        self.assertEqual(valid[1].sum(), 0)
        self.assertEqual(edges[0, 0, 0], 1)
        self.assertTrue((edges[0] != torch.arange(3)[:, None]).all())
        graph[0, 1] = 8
        self.assertEqual(knn(graph, mask, 1)[0][0, 0, 0], 2)

    def test_duplicate_identity_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            make_fixture(data)
            paths = split_files(data)
            with gzip.open(data / paths["test"][0], "wt") as stream:
                train_source = data / paths["train"][0]
                with gzip.open(train_source, "rt") as source:
                    stream.write(next(source))
            with self.assertRaisesRegex(ValueError, "Duplicate run/lumi/event"):
                scan_dataset(data, 10, 42, {"train": None, "val": None, "test": None})

    def invoke(self, *args):
        with (
            patch.object(sys, "argv", ["benchmark.py", *args]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            benchmark.main()

    def test_full_pipeline_and_smoke_without_opening_test(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, results = root / "data", root / "results"
            make_fixture(data)
            common = ("--data-dir", str(data), "--device", "cpu", "--cpu-threads", "1")
            run_args = (
                "--output-root",
                str(results),
                "--lc-cap",
                "10",
                "--batch-size",
                "2",
            )
            self.invoke("run", "--mode", "full", "--epochs", "2", *common, *run_args)
            full = next(results.glob("full-*"))
            run = json.loads((full / "PASS.json").read_text())
            self.assertEqual(run["events"], {"train": 12, "val": 3, "test": 3})
            manifest = read_manifest(full / "manifest.json.gz")
            for split in run["events"]:
                for event in manifest["events"][split]:
                    self.assertEqual(len(event["selected_indices"]), 10)
                    self.assertEqual(
                        sorted(set(event["selected_indices"])),
                        event["selected_indices"],
                    )
            curves = [
                read_csv(full / kind / "loss_curve.csv")
                for kind in ("transformer", "edgeconv")
            ]
            for a, b in zip(*curves):
                self.assertEqual(a["batch_order_sha256"], b["batch_order_sha256"])
                self.assertGreater(int(a["optimizer_steps_this_epoch"]), 0)
            comparison = read_csv(full / "evaluation/comparison.csv")
            self.assertEqual(len(comparison), 4)
            self.assertIn("## Test", (full / "evaluation/comparison.md").read_text())
            thresholds = json.loads((full / "evaluation/thresholds.json").read_text())
            for row in comparison:
                self.assertEqual(
                    float(row["threshold"]), thresholds["thresholds"][row["model"]]
                )
            for split in ("val", "test"):
                a, b = (
                    read_csv(full / f"evaluation/{split}_{kind}_events.csv")
                    for kind in ("transformer", "edgeconv")
                )
                for left, right in zip(a, b):
                    for key in (
                        "event",
                        "selected_lcs",
                        "auc_positive_pairs",
                        "auc_negative_pairs",
                    ):
                        self.assertEqual(left[key], right[key])
            self.invoke("evaluate", "--run-dir", str(full), *common)
            reevaluation = next(full.glob("reevaluation-*"))
            self.assertEqual(comparison, read_csv(reevaluation / "comparison.csv"))
            test_path = data / split_files(data)["test"][0]
            with gzip.open(test_path, "rt") as stream:
                records = [json.loads(line) for line in stream]
            records[0]["layer_clusters"]["x"][0] += 1
            with gzip.open(test_path, "wt") as stream:
                stream.writelines(json.dumps(event) + "\n" for event in records)
            with self.assertRaisesRegex(ValueError, "changed from the saved manifest"):
                self.invoke("evaluate", "--run-dir", str(full), *common)
            test_path.write_text("Unreadable payload deliberately reserved for smoke.")
            self.invoke("run", "--mode", "smoke", *common, *run_args)
            smoke = next(results.glob("smoke-*"))
            self.assertEqual(
                set(read_manifest(smoke / "manifest.json.gz")["events"]),
                {"train", "val"},
            )
            self.assertTrue((smoke / "PASS.json").exists())
            self.assertEqual(len(read_csv(smoke / "evaluation/comparison.csv")), 2)
            self.assertNotIn(
                "## Test", (smoke / "evaluation/comparison.md").read_text()
            )
            self.assertFalse(list((smoke / "evaluation").glob("test_*")))


if __name__ == "__main__":
    unittest.main()
