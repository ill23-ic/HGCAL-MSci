import unittest
from pathlib import Path

import numpy as np

from hgcal.metrics import catalog, evaluate_event
from hgcal.metrics.geometry import event_geometry
from hgcal.metrics.multiplicity import MultiplicityStratifiedReco
from hgcal.metrics.reco_counts import event_counts
from hgcal.metrics.shower_distances import shower_distances

METRICS_DIR = Path(__file__).resolve().parents[2] / "hgcal/metrics"


class CatalogTests(unittest.TestCase):
    def test_keys_are_unique_and_resolve(self) -> None:
        keys = [metric.key for metric in catalog.METRICS]
        self.assertEqual(len(keys), len(set(keys)))
        for metric in catalog.METRICS:
            self.assertTrue(callable(metric.implementation()), metric.key)

    def test_every_metric_module_is_catalogued(self) -> None:
        modules = {path.stem for path in METRICS_DIR.glob("*.py")} - {"__init__"}
        catalogued = {metric.module for metric in catalog.METRICS}
        self.assertEqual(modules - catalog.SUPPORT_MODULES, catalogued)

    def test_every_evaluate_event_output_is_catalogued(self) -> None:
        result = evaluate_event(
            [0, 0, 1, 1],
            [0, 0, 1, -1],
            [1.0, 2.0, 3.0, 4.0],
            truth_cut=0.7,
            reco_cut=0.5,
            embeddings=[[1.0, 0.0], [1.0, 0.1], [0.0, 1.0], [0.0, 1.1]],
            k=1,
            cp_energies=[3.0, 7.0],
        )
        known = catalog.by_key().keys() | catalog.COUNT_KEYS
        self.assertLessEqual(result["metrics"].keys(), known)
        self.assertLessEqual({"truth_fragmentation", "reco_mixing"}, known)

    def test_every_multiplicity_output_is_catalogued(self) -> None:
        labels = np.array([0, 0, 1, 1])
        embeddings = np.array([[0.0, 0.0], [0.0, 1.0], [4.0, 0.0], [4.0, 1.0]])
        stratified = MultiplicityStratifiedReco()
        stratified.add(
            2,
            event_counts(labels, labels, np.ones(4)),
            event_geometry(embeddings, labels),
            shower_distances(embeddings + 1.0, labels, np.ones(4)),
        )
        known = catalog.by_key().keys()
        metrics = stratified.metrics()
        self.assertIn("median inter-shower distance", metrics)
        for name in metrics:
            base = name.removeprefix("input ").split(" dim ")[0]
            self.assertIn(base, known)


if __name__ == "__main__":
    unittest.main()
