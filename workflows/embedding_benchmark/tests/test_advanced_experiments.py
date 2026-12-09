"""Geometry invariants, schedule state and actual CPU training/reload checks."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

import next_experiments as nx
import torch
from advanced_experiments import (
    AngularBias,
    ExperimentRun,
    WarmupPlateau,
    load_experiment_model,
    make_encoder,
)
from data import parse_event, split_files
from experiment_job_specs import recipes
from io_utils import sha256
from models import Encoder, ModelConfig
from test_benchmark import make_fixture, record
from train import TrainConfig, TrainingRun


def policy(name="cosine"):
    return dict(
        name=name,
        patience=2,
        factor=0.5,
        min_delta=0.01,
        min_lr=1e-6,
        max_reductions=2,
        monitor="full_validation_event_mean_infonce",
        warmup=0.05,
    )


class AdvancedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_angular_chord_periodicity_scale_and_z_proxy(self):
        cfg = ModelConfig("transformer", heads=2)
        angular = AngularBias(cfg, "angular")
        longitudinal = AngularBias(cfg, "angular_z")
        with torch.no_grad():
            angular.coefficients.fill_(1.0)
            longitudinal.coefficients.fill_(1.0)
        # Nearby directions across phi=-pi/+pi must remain nearby.
        x = torch.tensor([[[-1.0, 0.001, 1.0], [-1.0, -0.001, 1.0], [1.0, 0.0, 1.0]]])
        values = angular(x)
        self.assertLess(abs(float(values[0, 0, 0, 1])), 0.00001)
        self.assertGreater(abs(float(values[0, 0, 0, 2])), 1.0)
        torch.testing.assert_close(values, angular(x * 2))
        torch.testing.assert_close(values, values.transpose(-1, -2))
        # Identical direction with different depth: angular=0, Z proxy nonzero.
        ray = torch.tensor([[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]])
        self.assertAlmostEqual(float(angular(ray)[0, 0, 0, 1]), 0.0)
        self.assertAlmostEqual(float(longitudinal(ray)[0, 0, 0, 1]), -1.0)
        self.assertTrue(torch.isfinite(angular(torch.zeros(1, 3, 3))).all())

    def test_zero_initialization_masks_and_finite_gradients(self):
        cfg = ModelConfig("transformer", width=16, heads=4, layers=2, dropout=0.0)
        features = torch.randn(2, 4, 4)
        mask = torch.tensor([[False, False, True, True], [True, True, True, True]])
        torch.manual_seed(17)
        original = Encoder(cfg)
        for variant in ("angular", "angular_z"):
            torch.manual_seed(17)
            model = make_encoder(cfg, {"geometry": variant})
            torch.testing.assert_close(
                original(features, mask), model(features, mask), atol=1e-6, rtol=1e-5
            )
            loss = model(features, mask).square().sum()
            loss.backward()
            self.assertTrue(torch.isfinite(model.geometry.coefficients.grad).all())
            self.assertGreater(model.geometry.coefficients.grad.abs().sum(), 0)
            self.assertTrue((model(features, mask)[mask] == 0).all())

    def test_chunked_bias_matches_dense_values_and_gradients(self):
        cfg = ModelConfig("transformer", geometry_chunk_size=2, heads=2)
        for kind in ("angular", "angular_z"):
            module = AngularBias(cfg, kind)
            with torch.no_grad():
                module.coefficients.uniform_(-0.5, 0.5)
            x = torch.randn(2, 5, 3, requires_grad=True)
            chunked = module(x)
            dense = module.pairwise(x, x)
            torch.testing.assert_close(chunked, dense)
            a = torch.autograd.grad(
                chunked.square().sum(), (x, module.coefficients), retain_graph=True
            )
            b = torch.autograd.grad(dense.square().sum(), (x, module.coefficients))
            for left, right in zip(a, b):
                torch.testing.assert_close(left, right)

    def test_plateau_warmup_reduction_stop_and_serialization(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        opt = torch.optim.SGD([parameter], lr=0.1)
        scheduler = WarmupPlateau(
            opt,
            warmup_steps=2,
            peak_lr=0.1,
            patience=2,
            factor=0.5,
            min_delta=0.01,
            min_lr=0.001,
            max_reductions=1,
        )
        self.assertEqual(opt.param_groups[0]["lr"], 0.05)
        scheduler.observe(10.0)
        self.assertEqual(scheduler.best, float("inf"))
        scheduler.step()
        self.assertEqual(opt.param_groups[0]["lr"], 0.1)
        scheduler.step()
        for value in (1.0, 0.999, 1.001):
            scheduler.observe(value)
        self.assertEqual(scheduler.reductions, 1)
        self.assertEqual(opt.param_groups[0]["lr"], 0.05)
        self.assertFalse(scheduler.stop)
        clone = WarmupPlateau(
            opt,
            warmup_steps=2,
            peak_lr=0.1,
            patience=2,
            factor=0.5,
            min_delta=0.01,
            min_lr=0.001,
            max_reductions=1,
        )
        clone.load_state_dict(scheduler.state_dict())
        for value in (1.0, 1.0):
            scheduler.observe(value)
            clone.observe(value)
        self.assertTrue(scheduler.stop)
        self.assertEqual(scheduler.state_dict(), clone.state_dict())
        with self.assertRaises(ValueError):
            clone.observe(float("nan"))

    def test_lr_floor_and_meaningful_improvement_reset_patience(self):
        p = torch.nn.Parameter(torch.tensor([1.0]))
        opt = torch.optim.SGD([p], lr=0.1)
        scheduler = WarmupPlateau(
            opt, warmup_steps=0, peak_lr=0.1, patience=1, min_lr=0.05, max_reductions=3
        )
        scheduler.observe(1.0)
        scheduler.observe(1.0)
        self.assertEqual(scheduler.held_lr, 0.05)
        scheduler.observe(0.8)
        self.assertFalse(scheduler.stop)
        scheduler.observe(0.8)
        self.assertTrue(scheduler.stop)

    def test_instrumented_cosine_updates_match_existing_training(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cfg = ModelConfig("transformer", width=16, heads=4, layers=1, dropout=0.0)
            tc = TrainConfig(batch_size=2, microbatch_size=1)
            model = Encoder(cfg)
            base = TrainingRun(
                copy.deepcopy(model),
                cfg,
                tc,
                Path(tmp) / "a",
                "hash",
                torch.device("cpu"),
                5,
            )
            extended = ExperimentRun(
                copy.deepcopy(model),
                cfg,
                tc,
                Path(tmp) / "b",
                "hash",
                torch.device("cpu"),
                5,
                extension={"geometry": "none"},
                policy=policy(),
            )
            batch = [parse_event(record(i, [0, 0, 1, 1]), 0, 42)[0] for i in range(2)]
            for _ in range(2):
                self.assertEqual(base.update_batch(batch), extended.update_batch(batch))
            for a, b in zip(base.model.parameters(), extended.model.parameters()):
                torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)
            self.assertEqual(
                base.scheduler.state_dict(), extended.scheduler.state_dict()
            )

    def test_actual_plateau_geometry_training_readout_and_provenance(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            data = root / "data"
            make_fixture(data)
            for name in split_files(data)["test"]:
                (data / name).write_text("NEVER OPEN TEST")
            output = root / "plateau"
            nx.main(
                [
                    "train",
                    "--data-dir",
                    str(data),
                    "--output",
                    str(output),
                    "--device",
                    "cpu",
                    "--cpu-threads",
                    "1",
                    "--epochs",
                    "6",
                    "--batch-size",
                    "2",
                    "--schedule",
                    "plateau",
                    "--geometry-kind",
                    "angular_z",
                    "--geometry-chunk-size",
                    "3",
                    "--plateau-patience",
                    "1",
                    "--plateau-max-reductions",
                    "1",
                    "--plateau-min-delta",
                    "1000",
                ]
            )
            result = json.loads((output / "PASS.json").read_text())["models"][
                "transformer"
            ]
            self.assertTrue(result["early_stopped"])
            self.assertEqual(result["completed_epochs"], 3)
            checkpoint = torch.load(output / "transformer/last.pt", weights_only=True)
            self.assertTrue(checkpoint["scheduler"]["stop"])
            self.assertEqual(checkpoint["scheduler"]["reductions"], 1)
            self.assertTrue((output / "transformer/gradient_diagnostics.csv").exists())
            config = json.loads((output / "config.json").read_text())
            digest = sha256(output / "manifest.json.gz")
            model, _ = load_experiment_model(
                output / "transformer/best.pt",
                "transformer",
                digest,
                config,
                torch.device("cpu"),
            )
            self.assertIsInstance(model.geometry, AngularBias)
            altered = copy.deepcopy(config)
            altered["model_extensions"]["transformer"]["geometry"] = "angular"
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                load_experiment_model(
                    output / "transformer/best.pt",
                    "transformer",
                    digest,
                    altered,
                    torch.device("cpu"),
                )
            nx.main(
                [
                    "readout",
                    "--source-run",
                    str(output),
                    "--data-dir",
                    str(data),
                    "--output",
                    str(root / "readout"),
                    "--device",
                    "cpu",
                    "--latent-dc",
                    ".2",
                    "--physical-dc",
                    "20",
                    "--rhoc",
                    "2",
                ]
            )
            self.assertTrue((root / "readout/PASS.json").exists())

    def test_recipes_match_schedule_controls_and_geometry_axes(self):
        convergence = [
            nx.parser().parse_args(
                ["train", "--data-dir", "/tmp", "--output", "/tmp/new", *options]
            )
            for _, options in recipes("convergence")
        ]
        self.assertEqual([a.schedule for a in convergence], ["cosine", "plateau"])
        self.assertTrue(all(a.epochs == 150 and a.lc_cap == 0 for a in convergence))
        geometry = recipes("geometry-simple")
        self.assertEqual(len(geometry), 4)


if __name__ == "__main__":
    unittest.main()
