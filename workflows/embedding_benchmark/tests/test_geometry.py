"""Regression checks for geometry masks, gradients and checkpoint compatibility."""

import json
import tempfile
import unittest
from pathlib import Path

import test_benchmark
import torch
from models import Encoder, GeometryBias, ModelConfig, infonce


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_chunked_bias_matches_dense_and_has_finite_gradients(self):
        torch.manual_seed(13)
        bias = GeometryBias(ModelConfig("transformer", geometry_chunk_size=2)).train()
        torch.nn.init.normal_(bias.mlp[-1].weight, std=0.1)
        coordinates = torch.randn(2, 5, 3, requires_grad=True)
        chunked = bias(coordinates)
        dense = bias.pairwise(coordinates, coordinates)
        torch.testing.assert_close(chunked, dense)
        torch.testing.assert_close(bias(coordinates + 3), chunked, atol=1e-6, rtol=1e-5)
        chunked.square().mean().backward()
        self.assertTrue(torch.isfinite(coordinates.grad).all())
        for parameter in bias.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(float(bias.mlp[-1].weight.grad.abs().sum()), 0)

    def test_zero_bias_preserves_reference_initialization_and_masks(self):
        torch.manual_seed(42)
        plain = Encoder(ModelConfig("transformer", dropout=0)).eval()
        plain_gnn = Encoder(ModelConfig("edgeconv"))
        torch.manual_seed(42)
        geometric = Encoder(
            ModelConfig(
                "transformer", geometry_bias=True, geometry_chunk_size=2, dropout=0
            )
        ).eval()
        paired_gnn = Encoder(ModelConfig("edgeconv"))
        for name, parameter in plain.named_parameters():
            torch.testing.assert_close(
                parameter, dict(geometric.named_parameters())[name]
            )
        for left, right in zip(plain_gnn.parameters(), paired_gnn.parameters()):
            torch.testing.assert_close(left, right)

        features = torch.randn(3, 4, 4)
        padding = torch.tensor(
            [
                [False, False, False, False],
                [False, True, True, True],
                [True, True, True, True],
            ]
        )
        with torch.no_grad():
            prediction = geometric(features, padding)
            torch.testing.assert_close(
                prediction, plain(features, padding), atol=1e-6, rtol=1e-5
            )
        # Exercise a nonzero learned bias, padding masks and isolated events.
        torch.nn.init.normal_(geometric.geometry.mlp[-1].weight, std=0.1)
        prediction = geometric(features, padding)
        altered = features.clone()
        altered[padding] += 100
        altered[1:] *= 7
        torch.testing.assert_close(prediction[0], geometric(altered, padding)[0])
        torch.testing.assert_close(
            prediction[0], geometric(features[:1], padding[:1])[0], atol=1e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            prediction[1], geometric(features[1:2], padding[1:2])[0]
        )
        self.assertTrue(torch.isfinite(prediction).all())
        self.assertEqual(int(prediction[padding].count_nonzero()), 0)
        infonce(
            prediction, torch.tensor([[0, 0, 1, 1], [0, -2, -2, -2], [-2, -2, -2, -2]])
        ).backward()
        for parameter in geometric.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
        empty = geometric(torch.empty(2, 0, 4), torch.empty(2, 0, dtype=torch.bool))
        self.assertEqual(tuple(empty.shape), (2, 0, 3))

    def test_geometry_pipeline_and_legacy_checkpoint_reload(self):
        runner = test_benchmark.BenchmarkTests()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            test_benchmark.make_fixture(data)
            runtime = ("--data-dir", str(data), "--device", "cpu", "--cpu-threads", "1")
            for label, flags in (
                ("legacy", ()),
                (
                    "geometry",
                    (
                        "--geometry-bias",
                        "--geometry-chunk-size",
                        "2",
                        "--embedding-dim",
                        "8",
                        "--layers",
                        "4",
                        "--dropout",
                        "0",
                    ),
                ),
            ):
                output = root / label
                runner.invoke(
                    "run",
                    "--mode",
                    "full",
                    "--epochs",
                    "1",
                    "--lc-cap",
                    "10",
                    "--output-root",
                    str(output),
                    *runtime,
                    *flags,
                )
                path = next(output.glob("full-*"))
                config = json.loads((path / "config.json").read_text())
                if label == "geometry":
                    self.assertTrue(config["models"]["transformer"]["geometry_bias"])
                    self.assertFalse(config["models"]["edgeconv"]["geometry_bias"])
                    state = torch.load(
                        path / "transformer" / "best.pt", weights_only=True
                    )
                    self.assertGreater(
                        float(state["model"]["geometry.mlp.2.weight"].abs().sum()), 0
                    )
                else:
                    # Mimic a checkpoint/config pair created before geometry fields existed.
                    for kind in ("transformer", "edgeconv"):
                        checkpoint = path / kind / "best.pt"
                        state = torch.load(checkpoint, weights_only=True)
                        for field in (
                            "geometry_bias",
                            "geometry_hidden",
                            "geometry_chunk_size",
                        ):
                            del config["models"][kind][field]
                            del state["model_config"][field]
                        torch.save(state, checkpoint)
                    (path / "config.json").write_text(json.dumps(config))
                runner.invoke("evaluate", "--run-dir", str(path), *runtime)
                original = test_benchmark.read_csv(
                    path / "evaluation" / "comparison.csv"
                )
                restored = test_benchmark.read_csv(
                    next(path.glob("reevaluation-*")) / "comparison.csv"
                )
                self.assertEqual(original, restored)


if __name__ == "__main__":
    unittest.main()
