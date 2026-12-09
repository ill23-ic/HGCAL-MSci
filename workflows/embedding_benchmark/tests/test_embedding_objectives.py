"""Analytic objective checks, true CPU fixture training and raw-readout checks."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import next_experiments as nx
import torch
from data import parse_event, split_files
from embedding_objectives import (
    objective_components,
    objective_events,
    validate_objective,
)
from experiment_job_specs import recipes
from models import infonce
from test_benchmark import make_fixture, record


def spec(name="discriminative", **kw):
    return dict(
        name=name,
        temperature=0.1,
        delta_v=0.5,
        delta_d=1.5,
        reg_weight=0.001,
        energy_weighted=False,
        **kw,
    )


class ObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_native_analytic_separated_singletons_and_unknowns(self):
        z = torch.tensor(
            [[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [999.0, 0.0, 0.0]]], requires_grad=True
        )
        y = torch.tensor([[0, 1, -2]])
        w = torch.ones(1, 3)
        loss, parts = objective_components(z, y, w, spec())
        self.assertEqual(float(parts["variance"]), 0.0)
        self.assertEqual(float(parts["distance"]), 0.0)
        self.assertAlmostEqual(float(loss), 0.002, places=7)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue((z.grad[0, 2] == 0).all())

    def test_collapsed_centers_and_one_cluster_event(self):
        z = torch.zeros(1, 4, 3, requires_grad=True)
        y = torch.tensor([[0, 0, 1, 1]])
        loss, parts = objective_components(z, y, torch.ones(1, 4), spec())
        self.assertAlmostEqual(float(parts["distance"]), 9.0)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        loss, parts = objective_components(
            z, torch.zeros_like(y), torch.ones(1, 4), spec()
        )
        self.assertEqual(float(parts["distance"]), 0.0)

    def test_energy_weighted_centroids_and_event_reduction(self):
        # Cluster at x=0,2: weighted centre 1.5, zero margin => weighted var .75.
        z = torch.tensor(
            [[[0.0, 0.0], [2.0, 0.0]], [[10.0, 0.0], [10.0, 0.0]]], requires_grad=True
        )
        s = spec()
        s.update(delta_v=0.0, reg_weight=0.0, energy_weighted=True)
        loss, parts = objective_components(
            z,
            torch.tensor([[0, 0], [-1, -2]]),
            torch.tensor([[1.0, 3.0], [1.0, 1.0]]),
            s,
        )
        self.assertAlmostEqual(float(loss), 0.375, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_supcon_is_exact_archived_objective(self):
        z = torch.randn(2, 5, 3, requires_grad=True)
        y = torch.tensor([[0, 0, 1, 1, -2], [0, 1, 2, -1, -2]])
        loss, _ = objective_components(z, y, torch.ones(2, 5), spec("supcon"))
        torch.testing.assert_close(loss, infonce(z, y, 0.1), rtol=0, atol=0)
        e = parse_event(record(1, [0, 1]), 0, 42)[0]
        self.assertFalse(objective_events([e], spec("supcon"))[0].has_positive)
        self.assertTrue(objective_events([e], spec())[0].has_positive)

    def test_sphere_margin_guard_and_scale_invariance(self):
        s = spec("sphere_discriminative")
        with self.assertRaises(ValueError):
            validate_objective(s)
        s.update(delta_v=0.1, delta_d=0.4, reg_weight=0.0)
        z = torch.randn(1, 4, 3)
        y = torch.tensor([[0, 0, 1, 1]])
        w = torch.ones(1, 4)
        torch.testing.assert_close(
            objective_components(z, y, w, s)[0], objective_components(z * 7, y, w, s)[0]
        )

    def test_new_recipe_axes_and_controls(self):
        self.assertEqual(len(recipes("dimensions")), 6)
        self.assertEqual(len(recipes("depth")), 4)
        self.assertEqual(len(recipes("factorial-controlled")), 4)
        self.assertEqual(len(recipes("loss-pilot")), 4)
        for group in [
            "loss-pilot",
            "loss-tuning",
            "loss-final",
            "depth-lr",
            "optional-cap2048",
        ]:
            for name, args in recipes(group):
                a = nx.parser().parse_args(
                    ["train", "--data-dir", "/tmp", "--output", "/tmp/new", *args]
                )
                validate_objective(
                    dict(
                        name=a.loss,
                        temperature=a.temperature,
                        delta_v=a.delta_v,
                        delta_d=a.delta_d,
                        reg_weight=a.reg_weight,
                        energy_weighted=a.energy_weighted,
                    )
                )

    def test_actual_native_and_sphere_training_with_test_isolation(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            data = root / "data"
            make_fixture(data)
            for name in split_files(data)["test"]:
                (data / name).write_text("NEVER OPEN TEST")
            for kind in ["discriminative", "sphere_discriminative"]:
                out = root / kind
                args = [
                    "train",
                    "--data-dir",
                    str(data),
                    "--output",
                    str(out),
                    "--device",
                    "cpu",
                    "--epochs",
                    "1",
                    "--cpu-threads",
                    "1",
                    "--batch-size",
                    "2",
                    "--loss",
                    kind,
                ]
                if kind.startswith("sphere"):
                    args += ["--delta-v", ".1", "--delta-d", ".4", "--reg-weight", "0"]
                nx.main(args)
                self.assertTrue((out / "PASS.json").exists())
                state = torch.load(out / "transformer/best.pt", weights_only=True)
                self.assertEqual(state["model_extension"]["objective"]["name"], kind)
                self.assertIn(
                    "validation_distance",
                    (out / "transformer/loss_curve.csv").read_text(),
                )
                nx.main(
                    [
                        "readout",
                        "--source-run",
                        str(out),
                        "--data-dir",
                        str(data),
                        "--output",
                        str(root / (kind + "_read")),
                        "--device",
                        "cpu",
                        "--raw-dc",
                        "1",
                        "--latent-dc",
                        ".2",
                        "--physical-dc",
                        "20",
                        "--rhoc",
                        "2",
                    ]
                )
                result = json.loads((root / (kind + "_read") / "PASS.json").read_text())
                self.assertTrue(
                    any(
                        r["readout"] == "euclidean_average_linkage"
                        for r in result["comparisons"]
                    )
                )
                native = next(
                    r
                    for r in result["comparisons"]
                    if r["readout"] == "euclidean_average_linkage"
                )
                self.assertIn("euclidean_roc_auc", native["metrics"][0])
                import experiment_job_specs

                specs = root / (kind + "_specs")
                experiment_job_specs.main(
                    [
                        "plan",
                        "--group",
                        "readout",
                        "--source-run",
                        str(out),
                        "--data-dir",
                        str(data),
                        "--output-root",
                        str(root / (kind + "_planned")),
                        "--spec-dir",
                        str(specs),
                    ]
                )
                argv = json.loads((specs / "readout_pilot.json").read_text())["argv"]
                self.assertEqual(nx.parser().parse_args(argv).models, ["transformer"])

    def test_completed_epoch_resume_matches_uninterrupted_and_rejects_changed_horizon(
        self,
    ):
        from embedding_objectives import ObjectiveRun

        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            data = root / "data"
            make_fixture(data)
            for schedule in ("cosine", "plateau"):
                common = [
                    "train",
                    "--data-dir",
                    str(data),
                    "--device",
                    "cpu",
                    "--cpu-threads",
                    "1",
                    "--epochs",
                    "3",
                    "--batch-size",
                    "2",
                    "--loss",
                    "discriminative",
                    "--schedule",
                    schedule,
                ]
                full = root / (schedule + "_full")
                stopped = root / (schedule + "_stopped")
                resumed = root / (schedule + "_resumed")
                nx.main([*common, "--output", str(full)])
                original = ObjectiveRun.train_epoch

                def stop_before_second(runner, epoch, *args):
                    if epoch == 2:
                        raise RuntimeError(
                            "Simulated interruption between completed epochs"
                        )
                    return original(runner, epoch, *args)

                with patch.object(ObjectiveRun, "train_epoch", stop_before_second):
                    with self.assertRaises(RuntimeError):
                        nx.main([*common, "--output", str(stopped)])
                checkpoint = stopped / "transformer/last.pt"
                nx.main(
                    [
                        *common,
                        "--output",
                        str(resumed),
                        "--resume-from",
                        str(checkpoint),
                    ]
                )
                a = torch.load(full / "transformer/last.pt", weights_only=True)
                b = torch.load(resumed / "transformer/last.pt", weights_only=True)
                self.assertEqual(a["steps"], b["steps"])
                self.assertEqual(a["scheduler"], b["scheduler"])
                for key in a["model"]:
                    torch.testing.assert_close(
                        a["model"][key], b["model"][key], rtol=0, atol=0
                    )
                with self.assertRaisesRegex(ValueError, "horizon differs"):
                    nx.main(
                        [
                            *common,
                            "--epochs",
                            "4",
                            "--output",
                            str(root / (schedule + "_bad")),
                            "--resume-from",
                            str(checkpoint),
                        ]
                    )

    def test_resource_pilot_uses_training_records_without_changing_job(self):
        import profile_training_resources

        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            data = root / "data"
            make_fixture(data)
            source = root / "source"
            nx.main(
                [
                    "train",
                    "--data-dir",
                    str(data),
                    "--output",
                    str(source),
                    "--device",
                    "cpu",
                    "--epochs",
                    "1",
                    "--batch-size",
                    "2",
                    "--cpu-threads",
                    "1",
                ]
            )
            for name in split_files(data)["test"]:
                (data / name).write_text("NO TEST ACCESS")
            job = root / "job.json"
            content = json.dumps(
                {
                    "schema": 1,
                    "argv": [
                        "train",
                        "--reference-run",
                        str(source),
                        "--data-dir",
                        str(data),
                        "--output",
                        str(root / "real_result"),
                        "--models",
                        "transformer",
                        "edgeconv",
                        "--batch-size",
                        "2",
                        "--cpu-threads",
                        "1",
                        "--loss",
                        "discriminative",
                    ],
                }
            )
            job.write_text(content)
            profile_training_resources.main(
                [
                    "--spec",
                    str(job),
                    "--output",
                    str(root / "pilot"),
                    "--device",
                    "cpu",
                    "--microbatches",
                    "1",
                    "2",
                ]
            )
            result = json.loads((root / "pilot/PROFILE.json").read_text())
            self.assertEqual(len(result["results"]), 4)
            self.assertTrue(
                all(r["status"] == "fit_one_update" for r in result["results"])
            )
            self.assertEqual(job.read_text(), content)
            self.assertFalse((root / "real_result").exists())


if __name__ == "__main__":
    unittest.main()
