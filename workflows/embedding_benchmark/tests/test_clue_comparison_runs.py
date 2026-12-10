"""Fixture end-to-end checks; native CLUE remains a separate preflight requirement."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import clue_comparison_runs as fm
import numpy as np
import torch
from data import scan_dataset
from eta_phi_transformer import (
    EtaPhiTransformer,
    EuclideanGeometryBias,
    eta_phi_features,
)
from evaluate import EvalConfig
from io_utils import sha256, write_json
from max_geo_adapter import (
    CompatibleRMSNorm,
    MaxEncoder,
    feature_tensor,
    to_dense_batch,
)
from models import ModelConfig
from spatial_transformer import SpatialConfig, SpatialTransformer
from test_benchmark import make_fixture
from train import TrainConfig

UPSTREAM = Path(
    os.environ.get(
        "HGCAL_TEST_CALOEMBED",
        str(Path(__file__).resolve().parents[4] / "external/CaloEmbed"),
    )
)


def cluster(points, energy, parameters):
    # Deterministic stand-in for orchestration tests, not CLUE validation.
    return np.where(points[:, 0] < np.median(points[:, 0]), 0, 1)


class FourModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_rmsnorm_and_dense_batch(self):
        x = torch.randn(3, 7, 8, requires_grad=True)
        compat = CompatibleRMSNorm(8)
        if hasattr(torch.nn, "RMSNorm"):
            torch.testing.assert_close(
                torch.nn.RMSNorm(8)(x), compat(x), rtol=1e-6, atol=1e-6
            )
        else:
            torch.testing.assert_close(
                compat(x),
                x
                * torch.rsqrt(
                    x.square().mean(-1, keepdim=True) + torch.finfo(x.dtype).eps
                ),
                rtol=1e-6,
                atol=1e-6,
            )
        packed = torch.randn(5, 4, requires_grad=True)
        dense, mask = to_dense_batch(packed, torch.tensor([0, 0, 1, 1, 1]))
        torch.testing.assert_close(dense[mask], packed)
        dense.sum().backward()
        torch.testing.assert_close(packed.grad, torch.ones_like(packed))
        features = torch.tensor([[[1.0, 2.0, 1.0, 0.7]]])
        seven = feature_tensor(features, "recipe")
        self.assertEqual(seven.shape[-1], 7)
        self.assertAlmostEqual(float(seven[0, 0, 2]), 0.75)

    @unittest.skipUnless(
        UPSTREAM.exists(),
        "Pinned upstream checkout not included in source-only releases",
    )
    def test_actual_upstream_forward_masking_and_gradients(self):
        spec = dict(
            name="geo_transformer",
            in_dim=4,
            hidden_dim=16,
            num_layers=2,
            n_heads=4,
            out_dim=3,
            geom_idx=[0, 1, 2],
            bias_hidden=8,
            bias_chunk=2,
            ffn_mult=2,
            drop_path=0.0,
        )
        model = MaxEncoder(UPSTREAM, "matched", spec)
        x = torch.randn(2, 5, 4)
        padding = torch.tensor([[False] * 5, [False, False, False, True, True]])
        model.eval()
        dense = model(x, padding)
        single = model(x[1:2, :3], torch.zeros((1, 3), dtype=torch.bool))
        torch.testing.assert_close(dense[1, :3], single[0], atol=1e-6, rtol=1e-5)
        self.assertTrue((dense[padding] == 0).all())
        dense.square().mean().backward()
        self.assertTrue(
            all(
                p.grad is None or torch.isfinite(p.grad).all()
                for p in model.parameters()
            )
        )
        with patch.object(torch.nn, "RMSNorm", None):
            fallback = MaxEncoder(UPSTREAM, "matched", spec)
        fallback.load_state_dict(model.state_dict())
        fallback.eval()
        torch.testing.assert_close(fallback(x, padding), dense, atol=1e-6, rtol=1e-5)

    def test_grid_outlier_metrics_and_invalid_parameters(self):
        for raw in (False, True):
            grid = fm.default_grid(raw)
            fm.validate_grid(grid)
            self.assertEqual(len(grid), 17)
        grid = fm.default_grid(True)
        grid[0]["dc"] = -1
        with self.assertRaises(ValueError):
            fm.validate_grid(grid)
        from metrics import event_metrics

        result = event_metrics(
            np.array([-1, -1]), np.array([0, 0]), np.ones(2), 0.7, 0.5
        )
        self.assertEqual(result["reco_all"], 0)
        self.assertEqual(result["matched_showers"], 0)

    def fixture(self, root):
        data = root / "data"
        make_fixture(data)
        _, manifest = scan_dataset(
            data, 0, 42, {"train": None, "val": None, "test": None}
        )
        config = dict(
            lc_cap=0,
            mode="full",
            train=asdict(TrainConfig(epochs=2, batch_size=8, microbatch_size=8)),
            evaluation=asdict(EvalConfig()),
            models={
                k: asdict(ModelConfig(k, dropout=0.0))
                for k in ("transformer", "edgeconv")
            },
            loss=dict(name="supervised_infonce", temperature=0.1, precision="float32"),
        )
        source = root / "reference"
        source.mkdir()
        write_json(source / "config.json", config)
        write_json(source / "manifest.json.gz", manifest, compressed=True)
        digest = sha256(source / "manifest.json.gz")
        # Poison test after manifest capture: runtime must not open the test payload.
        for file in manifest["file_splits"]["test"]:
            (data / file).write_bytes(b"NOT A GZIP TEST PAYLOAD")
        return source, config, manifest, digest, data

    def execute(
        self,
        command,
        variant="matched",
        controls=False,
        pilot=False,
        eval_outputs=False,
        eta_phi_inputs="eta-phi",
        eta_phi_bias="eta-phi",
    ):
        with (
            tempfile.TemporaryDirectory() as temp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(temp)
            source, config, manifest, digest, data = self.fixture(root)
            if controls:
                from train import train_both

                events = scan_dataset(data, 0, 42, {"train": None, "val": None})[0]
                train_both(
                    source, events, config, digest, torch.device("cpu"), lambda: None
                )
                (source / "evaluation").mkdir()
                models = {
                    k: fm.load_model(
                        source / k / "best.pt", k, digest, config, torch.device("cpu")
                    )[0]
                    for k in ("transformer", "edgeconv")
                }
                inferred = fm.infer_events(
                    models, events["val"], 8, torch.device("cpu"), False, lambda: None
                )
                metrics, _ = fm.score_partition(
                    "val",
                    manifest["events"]["val"],
                    events["val"],
                    inferred,
                    dict(transformer=0.05, edgeconv=0.05),
                    fm.EvalConfig(**config["evaluation"]),
                    42,
                    source / "evaluation",
                    lambda: None,
                )
                write_json(
                    source / "evaluation/summary.json",
                    dict(
                        selected_thresholds=dict(transformer=0.05, edgeconv=0.05),
                        metrics=metrics,
                    ),
                )
            args = SimpleNamespace(
                source_run=source,
                data_dir=data,
                output=root / "out",
                command=command,
                device="cpu",
                cpu_threads=1,
                variant=variant,
                caloembed=UPSTREAM,
                grid=None,
                common_controls=controls,
                pilot_only=pilot,
                eval_outputs=eval_outputs,
                out_dim=4,
                inputs=eta_phi_inputs,
                bias=eta_phi_bias,
            )
            with (
                patch.object(
                    fm, "reference", return_value=(source, config, manifest, digest)
                ),
                patch.object(fm, "preflight"),
                patch.object(fm, "native_clue", side_effect=cluster),
                patch.object(
                    fm,
                    "tune_clue",
                    side_effect=lambda e, p, g: fm_tune(e, p, g, cluster),
                ),
            ):
                fm.run(args)
            run = json.loads((args.output / "RUN.json").read_text())
            if pilot:
                self.assertEqual(run["status"], "pilot_complete")
                self.assertTrue((args.output / "PILOT.json").exists())
                from comparison_export_index import inspect_run

                with self.assertRaises(ValueError):
                    inspect_run(args.output, digest, manifest["events"]["val"])
                return
            self.assertEqual(run["status"], "complete")
            self.assertFalse(run["test_records_opened"])
            name = dict(
                pure="pure_clue",
                max="max_geo_" + variant,
                spatial="spatial_infonce",
                eta_phi="eta_phi_infonce",
            )[command]
            export = json.loads((args.output / name / "EXPORT.json").read_text())
            self.assertEqual(len(export["files"]), len(manifest["events"]["val"]))
            for item in export["files"]:
                with np.load(
                    args.output / name / item["file"], allow_pickle=False
                ) as shard:
                    self.assertEqual(len(shard["reco"]), len(shard["truth"]))
                    self.assertEqual(
                        len(shard["truth"]), len(item["entry"]["selected_indices"])
                    )
                    np.testing.assert_array_equal(
                        shard["selected_indices"], np.arange(len(shard["truth"]))
                    )
                    self.assertIn("physical_xyz", shard)
                    if command != "pure":
                        self.assertIn("average_linkage_reco", shard)
                    if command == "spatial":
                        self.assertEqual(shard["raw"].shape[1], 4)
            if eval_outputs:
                clusterings = (
                    ("clue",)
                    if command == "pure"
                    else ("clue", "average_linkage", "agglomerative")
                )
                for clustering in clusterings:
                    saved = json.loads(
                        (
                            args.output
                            / "eval_outputs"
                            / name
                            / f"{name}_{clustering}_metrics.json"
                        ).read_text()
                    )
                    self.assertEqual(
                        sum(saved["n_events"].values()), len(manifest["events"]["val"])
                    )
                    self.assertEqual(
                        set(saved["metrics"]["reco efficiency"]), set(saved["n_events"])
                    )
                    for kind in ("by_multiplicity.png", "report.txt"):
                        self.assertTrue(
                            (
                                args.output
                                / "eval_outputs"
                                / name
                                / f"{name}_{clustering}_{kind}"
                            ).is_file()
                        )
                for kind in ("spread_ratio", "cosine_ratio"):
                    self.assertTrue(
                        (
                            args.output / "eval_outputs" / name / f"{name}_{kind}.png"
                        ).is_file()
                    )
                distances = json.loads(
                    (
                        args.output
                        / "eval_outputs"
                        / name
                        / f"{name}_shower_distances.json"
                    ).read_text()
                )
                self.assertIn(
                    "input separation margin (median inter - Q99 intra)",
                    distances["values"],
                )
                self.assertTrue(
                    (
                        args.output
                        / "eval_outputs"
                        / name
                        / f"{name}_shower_distances.png"
                    ).is_file()
                )
            from comparison_export_index import inspect_run

            indexed = inspect_run(args.output, digest, manifest["events"]["val"])
            if controls:
                self.assertEqual(
                    set(indexed["exports"]),
                    {"pure_clue", "transformer_clue", "edgeconv_clue"},
                )
            first = args.output / name / export["files"][0]["file"]
            first.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "shard changed"):
                inspect_run(args.output, digest, manifest["events"]["val"])
            if command == "max":
                state = torch.load(
                    args.output / "max_geo_transformer/best.pt", weights_only=True
                )
                model = MaxEncoder(UPSTREAM, variant, run["model_spec"])
                model.load_state_dict(state["model"])
                self.assertGreater(state["steps"], 0)
            elif command == "spatial":
                state = torch.load(
                    args.output / "spatial_transformer/best.pt", weights_only=True
                )
                model = SpatialTransformer(SpatialConfig(**run["model_spec"]))
                model.load_state_dict(state["model"])
                self.assertEqual(run["model_spec"]["out_dim"], 4)
                self.assertGreater(state["steps"], 0)
            elif command == "eta_phi":
                state = torch.load(
                    args.output / "eta_phi_transformer/best.pt", weights_only=True
                )
                spec = dict(run["model_spec"])
                inputs, bias = spec.pop("inputs"), spec.pop("bias")
                model = EtaPhiTransformer(ModelConfig(**spec), inputs, bias)
                model.load_state_dict(state["model"])
                self.assertEqual(bias, eta_phi_bias)
                self.assertEqual(spec["geometry_bias"], bias != "none")
                self.assertEqual(
                    len(run["features"]), 4 if inputs == "benchmark" else 7
                )
                self.assertGreater(state["steps"], 0)
            else:
                self.assertIsNone(export["metrics"]["cosine_roc_auc"])

    def test_pure_full_export_test_isolation(self):
        self.execute("pure")

    def test_pure_eval_outputs(self):
        self.execute("pure", eval_outputs=True)

    def test_spatial_actual_training_reload_full_export_eval_outputs(self):
        self.execute("spatial", eval_outputs=True)

    def test_spatial_worst_size_resource_pilot(self):
        self.execute("spatial", pilot=True)

    def test_eta_phi_actual_training_reload_full_export(self):
        self.execute("eta_phi")

    def test_euclidean_bias_on_benchmark_inputs_trains_and_reloads(self):
        self.execute("eta_phi", eta_phi_inputs="benchmark", eta_phi_bias="euclidean")

    def test_euclidean_bias_depends_only_on_pairwise_distance(self):
        config = ModelConfig(
            "transformer", width=16, layers=1, heads=4, geometry_bias=True
        )
        model = EtaPhiTransformer(config, "benchmark", "euclidean")
        geometry = model.geometry
        assert isinstance(geometry, EuclideanGeometryBias)
        torch.nn.init.normal_(geometry.mlp[-1].weight)
        points = torch.randn(1, 6, 3)
        rotation = torch.linalg.qr(torch.randn(3, 3))[0]
        moved = points @ rotation.T + torch.tensor([0.3, -0.2, 0.5])
        torch.testing.assert_close(
            geometry(points), geometry(moved), atol=1e-5, rtol=1e-5
        )
        self.assertEqual(geometry(points).shape, (1, 4, 6, 6))
        with self.assertRaises(ValueError):
            EtaPhiTransformer(
                replace(config, geometry_bias=False), "benchmark", "euclidean"
            )

    def test_default_eta_phi_model_is_unchanged_by_bias_options(self):
        config = ModelConfig(
            "transformer", width=16, layers=2, heads=4, geometry_bias=True
        )
        torch.manual_seed(0)
        default = EtaPhiTransformer(config)
        torch.manual_seed(0)
        explicit = EtaPhiTransformer(config, "eta-phi", "eta-phi")
        for (name, a), (_, b) in zip(
            default.state_dict().items(), explicit.state_dict().items()
        ):
            torch.testing.assert_close(a, b, msg=name)
        self.assertEqual(default.bias, "eta-phi")
        self.assertEqual(
            EtaPhiTransformer(replace(config, geometry_bias=False)).bias, "none"
        )

    def test_eta_phi_features_recover_eta_and_phi(self):
        xyz = torch.tensor([[100.0, 0.0, 400.0], [0.0, -50.0, -350.0]])
        features = torch.cat((xyz / 300.0, torch.ones(2, 1)), -1)
        derived = eta_phi_features(features)
        torch.testing.assert_close(derived[:, :4], features)
        rho = xyz[:, :2].norm(dim=-1)
        theta = torch.atan2(rho, xyz[:, 2])
        torch.testing.assert_close(
            derived[:, 4], -torch.log(torch.tan(theta / 2)), rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            derived[:, 5:], torch.tensor([[0.0, 1.0], [-1.0, 0.0]]), atol=1e-6, rtol=0
        )
        self.assertTrue(torch.isfinite(eta_phi_features(torch.zeros(1, 4))).all())

    def test_eta_phi_forward_masking_and_gradients(self):
        for geometry_bias in (True, False):
            model = EtaPhiTransformer(
                ModelConfig(
                    "transformer",
                    width=16,
                    layers=2,
                    heads=4,
                    dropout=0.0,
                    geometry_bias=geometry_bias,
                )
            )
            if model.geometry is not None:
                torch.nn.init.normal_(model.geometry.mlp[-1].weight)
            self.assertEqual(model.geometry is not None, geometry_bias)
            x = torch.randn(2, 5, 4)
            padding = torch.tensor([[False] * 5, [False, False, False, True, True]])
            model.eval()
            dense = model(x, padding)
            single = model(x[1:2, :3], torch.zeros((1, 3), dtype=torch.bool))
            torch.testing.assert_close(dense[1, :3], single[0], atol=1e-5, rtol=1e-5)
            self.assertTrue((dense[padding] == 0).all())
            dense.square().mean().backward()
            self.assertTrue(
                all(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in model.parameters()
                )
            )

    def test_spatial_forward_masking_and_gradients(self):
        model = SpatialTransformer(
            SpatialConfig(
                d_model=16, n_heads=4, n_layers=2, dim_feedforward=32, dropout=0.0
            )
        )
        x = torch.randn(2, 5, 4)
        padding = torch.tensor([[False] * 5, [False, False, False, True, True]])
        model.eval()
        dense = model(x, padding)
        single = model(x[1:2, :3], torch.zeros((1, 3), dtype=torch.bool))
        torch.testing.assert_close(dense[1, :3], single[0], atol=1e-6, rtol=1e-5)
        self.assertTrue((dense[padding] == 0).all())
        dense.square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_original_weights_common_clue_controls(self):
        self.execute("pure", controls=True)

    @unittest.skipUnless(UPSTREAM.exists(), "Pinned upstream checkout required")
    def test_worst_size_resource_pilot_not_scientific_completion(self):
        self.execute("max", pilot=True)

    def test_native_api_contract(self):
        import sys
        from unittest.mock import MagicMock

        native = MagicMock()
        native.backends = ["cpu serial"]
        native.clusterer.return_value.cluster_ids = np.array([0, -1])
        params = fm.default_grid(True)[0]
        with (
            patch.dict(sys.modules, {"CLUEstering": native}),
            patch("importlib.metadata.version", return_value="2.14.0"),
        ):
            labels = fm.native_clue(np.ones((2, 3)), np.ones(2), params)
        native.clusterer.assert_called_once_with(
            params["dc"], params["rhoc"], params["do"], params["dm"]
        )
        native.clusterer.return_value.choose_metric.assert_called_once_with(
            "weighted_chebyshev", [1.0, 1.0, 0.1043]
        )
        np.testing.assert_array_equal(labels, [0, -1])

    @unittest.skipUnless(UPSTREAM.exists(), "Pinned upstream checkout required")
    def test_matched_actual_training_reload_full_export(self):
        self.execute("max")

    @unittest.skipUnless(UPSTREAM.exists(), "Pinned upstream checkout required")
    def test_recipe_actual_margin_training_reload_full_export(self):
        self.execute("max", "recipe")

    def test_archived_replay_detects_metric_drift(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(temp)
            source, config, manifest, digest, data = self.fixture(root)
            events = scan_dataset(data, 0, 42, {"val": None})[0]["val"]
            raw = [e.features[:, :3] for e in events]
            labels = [e.labels for e in events]
            fake = dict(
                events=0,
                selected_lcs=0,
                truth_showers=0,
                reco_labelled=0,
                matched_showers=0,
                mean_event_ari=0.0,
                matching_efficiency=0.0,
                matching_purity=0.0,
                cosine_roc_auc=0.0,
            )
            result = fm.check_archived_replay(events, raw, labels, config, fake)
            self.assertEqual(result["status"], "mismatch")

    def test_production_reference_manifest_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config.json").write_text("{}")
            with self.assertRaises((KeyError, ValueError)):
                fm.reference(root, check_runtime=False)


fm_tune = fm.tune_clue
if __name__ == "__main__":
    unittest.main()
