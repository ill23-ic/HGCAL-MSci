import dataclasses
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "workflows"), str(ROOT / "archive/grouping_lab/hgcal_lab")]

from hgcal_lab.data import contract as old_contract
from hgcal_lab.data import manifest as old_manifest
from hgcal_lab.eval import predictions as old_predictions
from hgcal_lab.models import local_attention as old_attention
from hgcal_lab.models.graph import knn_indices as old_knn
from learned_coordinates_clue import local_attention
from raw_clue_baseline import prediction_store

from hgcal.data import contract, manifest


class DataExtractionTests(unittest.TestCase):
    def event(self, cls):
        rng = np.random.default_rng(28)
        return cls(
            rng.normal(size=(20, 3)),
            rng.random(20),
            np.arange(20) % 3,
            (1, 2, 3),
            meta={
                "source": "fixture.jsonl.gz",
                "record_index": 0,
                "source_sha256": "fixture-hash",
                "n_gen": 3,
            },
        )

    def test_contract_bytes_and_manifest_version_preserved(self):
        self.assertEqual(
            (ROOT / "hgcal/data/contract.py").read_bytes(),
            (
                ROOT / "archive/grouping_lab/hgcal_lab/hgcal_lab/data/contract.py"
            ).read_bytes(),
        )
        self.assertEqual(manifest.MANIFEST_VERSION, old_manifest.MANIFEST_VERSION)

    def test_features_selection_and_serialized_manifests(self):
        old, new = self.event(old_contract.Event), self.event(contract.Event)
        for method in ("features", "graph_coordinates", "clue_weights", "known"):
            np.testing.assert_array_equal(
                getattr(old, method)(), getattr(new, method)()
            )
        for epoch in (None, 0, 1, 100):
            for cap in (0, 1, 8, 100):
                a = old_manifest.stable_selection(
                    old_manifest.event_key(old), old.n, cap, 42, epoch
                )
                b = manifest.stable_selection(
                    manifest.event_key(new), new.n, cap, 42, epoch
                )
                np.testing.assert_array_equal(a, b)
                self.assertEqual(
                    old_manifest.selection_digest(a), manifest.selection_digest(b)
                )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "fixture.jsonl.gz"
            contract.write_jsonl_gz(source, [new])
            a = list(old_contract.read_jsonl_gz(source))[0]
            b = list(contract.read_jsonl_gz(source))[0]
            np.testing.assert_array_equal(a.features(), b.features())
            self.assertEqual(a.meta, b.meta)
            sm = old_manifest.build_split_manifest(
                root, {"val": [source]}, "fixture", 42
            )
            sm.write(root / "splits.json")
            migrated = manifest.SplitManifest.read(root / "splits.json")
            self.assertEqual(dataclasses.asdict(sm), dataclasses.asdict(migrated))
            self.assertEqual(migrated.verify(root), sm.verify(root))
            old_selection = old_manifest.SelectionManifest("val", 8, 42)
            new_selection = manifest.SelectionManifest("val", 8, 42)
            old_selection.add(a, "fixture-hash")
            new_selection.add(b, "fixture-hash")
            old_selection.write(root / "old.jsonl")
            new_selection.write(root / "new.jsonl")
            self.assertEqual(
                (root / "old.jsonl").read_bytes(), (root / "new.jsonl").read_bytes()
            )
            loaded = manifest.SelectionManifest.read(root / "old.jsonl")
            np.testing.assert_array_equal(
                loaded.select(b).xyz, old_selection.select(a).xyz
            )
            changed = dataclasses.replace(
                b, meta={**b.meta, "source_sha256": "changed"}
            )
            with self.assertRaisesRegex(
                manifest.MismatchError, "source SHA-256 differs"
            ):
                loaded.select(changed)
            # A legacy record without a content hash can still use a saved selection.
            unqualified = dataclasses.replace(
                b, meta={k: v for k, v in b.meta.items() if k != "source_sha256"}
            )
            np.testing.assert_array_equal(
                loaded.select(unqualified).xyz, loaded.select(b).xyz
            )

    def test_knn_and_encoder_checkpoint_forward_gradient_parity(self):
        torch.manual_seed(32)
        for n in (1, 12):
            features, xyz = torch.randn(n, 4), torch.randn(n, 3)
            for k in (0, 3, 30):
                for exclude in (False, True):
                    self.assertTrue(
                        torch.equal(
                            local_attention.knn_indices(xyz, k, exclude),
                            old_knn(xyz, k, exclude),
                        )
                    )
            for normalise in (False, True):
                kwargs = dict(
                    hidden=16,
                    layers=2,
                    heads=4,
                    embedding_dim=3,
                    dropout=0.0,
                    normalize_output=normalise,
                )
                a = old_attention.LocalAttentionEncoder(**kwargs).eval()
                b = local_attention.LocalAttentionEncoder(**kwargs).eval()
                b.load_state_dict(a.state_dict(), strict=True)
                x, y = a(features, xyz), b(features, xyz)
                self.assertTrue(torch.equal(x, y))
                x.square().sum().backward()
                y.square().sum().backward()
                for p, q in zip(a.parameters(), b.parameters()):
                    self.assertTrue(torch.equal(p.grad, q.grad))

    def test_prediction_store_cross_reads_old_and_new(self):
        old_event, new_event = (
            self.event(old_contract.Event),
            self.event(contract.Event),
        )
        idx = np.array([1, 3, 5, 8])
        old_event, new_event = (
            old_manifest.apply_selection(old_event, idx),
            manifest.apply_selection(new_event, idx),
        )
        a = old_predictions.record_from_event(
            old_event, "val", labels=old_event.labels, embedding=old_event.xyz
        )
        b = prediction_store.record_from_event(
            new_event, "val", labels=new_event.labels, embedding=new_event.xyz
        )
        self.assertEqual(a.identity(), b.identity())
        with tempfile.TemporaryDirectory() as directory:
            for writer, reader, record, name in (
                (
                    old_predictions.PredictionStore,
                    prediction_store.PredictionStore,
                    a,
                    "old",
                ),
                (
                    prediction_store.PredictionStore,
                    old_predictions.PredictionStore,
                    b,
                    "new",
                ),
            ):
                store = writer.create(
                    Path(directory) / name,
                    model_id="fixture",
                    objective_id="none",
                    readout_id="fixture",
                    split="val",
                    data_source="synthetic",
                )
                store.add(record)
                store.close()
                restored = list(reader.open(store.dir))[0]
                self.assertEqual(record.identity(), restored.identity())
                np.testing.assert_array_equal(record.labels, restored.labels)
                np.testing.assert_array_equal(record.embedding, restored.embedding)
                np.testing.assert_array_equal(record.energy, restored.energy)
                if name == "new":
                    self.assertNotIn(
                        "hgcal_eval", json.dumps(store.index["conventions"])
                    )
                    self.assertIn("scoring_protocol", store.index)

    def test_source_closures_are_self_contained(self):
        import shutil

        from learned_coordinates_clue.train_and_cluster import (
            source_files as learned_sources,
        )
        from raw_clue_baseline.run_raw_clue import source_files as raw_sources

        for workflow, sources, local_file in (
            ("learned-clue", learned_sources(), "local_attention.py"),
            ("raw-clue", raw_sources(), "prediction_store.py"),
        ):
            self.assertTrue(all(path.is_file() for path in sources))
            self.assertFalse(
                any("shared" in path.relative_to(ROOT).parts for path in sources)
            )
            self.assertTrue(any(path.name == local_file for path in sources))
            self.assertIn(ROOT / "hgcal/data/contract.py", sources)
            self.assertIn(ROOT / "hgcal/data/manifest.py", sources)
            with tempfile.TemporaryDirectory() as directory:
                destination = Path(directory)
                for source in sources:
                    target = destination / source.relative_to(ROOT)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
                result = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        str(destination / "run.py"),
                        workflow,
                        "--help",
                    ],
                    cwd=directory,
                    text=True,
                    capture_output=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("usage:", result.stdout)

    def test_launch_without_importing_historical_packages(self):
        code = """
import importlib.abc
import runpy
import sys
class RejectHistorical(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('hgcal_lab', 'hgcal_eval'):
            raise AssertionError('Historical dependency imported: ' + fullname)
sys.meta_path.insert(0, RejectHistorical())
sys.argv = [sys.argv[1], sys.argv[2], '--help']
runpy.run_path(sys.argv[0], run_name='__main__')
"""
        with tempfile.TemporaryDirectory() as directory:
            for workflow in ("learned-clue", "raw-clue"):
                result = subprocess.run(
                    [sys.executable, "-c", code, str(ROOT / "run.py"), workflow],
                    cwd=directory,
                    text=True,
                    capture_output=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
