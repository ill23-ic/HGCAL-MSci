import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'workflows/embedding_benchmark'
sys.path[:0] = [str(ROOT / 'workflows'), str(BENCH / 'src')]

from hgcal.metrics import METRICS_VERSION
from hgcal.metrics import caloembed, partition
from learned_coordinates_clue import train_and_cluster as learned
from raw_clue_baseline import run_raw_clue as raw


class MetricMigrationTests(unittest.TestCase):
    def test_learned_diagnostics_preserve_previous_values(self):
        rng = np.random.default_rng(20261202)
        for n in (1, 2, 30):
            for _ in range(20):
                truth, pred = rng.integers(-1, 4, (2, n))
                weights = rng.random(n).astype(np.float32)
                known = truth >= 0
                y, p, w = truth[known], pred[known], weights[known]
                i, j = np.triu_indices(len(y), 1)
                same_truth = y[i] == y[j]
                same_pred = (p[i] == p[j]) & (p[i] >= 0) & (p[j] >= 0)
                tp = int((same_truth & same_pred).sum())
                denom = int(same_truth.sum() + same_pred.sum())
                expected = dict(pair_f1=2 * tp / denom if denom else 0.,
                                assigned_lc_fraction=float((pred >= 0).mean()),
                                known_energy_coverage=float(w[p >= 0].sum() / w.sum()) if w.sum() else 0.,
                                n_clusters=int(len(np.unique(pred[pred >= 0]))), known_nodes=len(y))
                self.assertEqual(learned.diagnostics(truth, pred, weights), expected)
        self.assertIs(learned.pair_metrics, partition.pair_metrics)
        self.assertEqual(learned.SCORING_PROTOCOL['pair_undefined'], 'zero')

    def test_raw_scoring_adapter_restores_upstream(self):
        old_p, old_e = object(), object()
        pipeline = SimpleNamespace(compute_purity=old_p, compute_efficiency=old_e)
        with raw.shared_scoring(pipeline):
            self.assertIs(pipeline.compute_purity, caloembed.compute_purity)
            self.assertIs(pipeline.compute_efficiency, caloembed.compute_efficiency)
        self.assertIs(pipeline.compute_purity, old_p)
        self.assertIs(pipeline.compute_efficiency, old_e)
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            with raw.shared_scoring(pipeline):
                raise RuntimeError('fixture')
        self.assertIs(pipeline.compute_purity, old_p)
        self.assertIs(pipeline.compute_efficiency, old_e)
        protocol = raw.scoring_protocol({'metrics': {'min_lc': 5, 'purity_threshold': .3}})
        self.assertEqual(protocol['metrics_version'], METRICS_VERSION)
        self.assertEqual(protocol['min_lc'], 5)
        self.assertEqual(protocol['purity_threshold'], .3)
        self.assertEqual(protocol['efficiency_threshold'], .5)

    def test_comparison_uses_shared_metrics_but_frozen_readout(self):
        code = '''
import sys
sys.path.insert(0, sys.argv[1])
import clue_comparison_runs as comparison
from hgcal.metrics.matching import event_metrics
from hgcal.metrics import METRICS_VERSION
assert comparison.event_metrics is event_metrics
assert comparison.build_linkage.__module__ == 'metrics'
provenance = comparison.scoring_provenance(.7, .5)
assert provenance['metrics_version'] == METRICS_VERSION
assert 'hgcal/metrics/matching.py' in provenance['source_sha256']
'''
        subprocess.run([sys.executable, '-c', code, str(BENCH / 'src')], cwd=ROOT, check=True, timeout=45)

    def test_partition_import_does_not_require_scipy_or_torch(self):
        code = "from hgcal.metrics.partition import pair_metrics; import sys; assert 'scipy' not in sys.modules; assert 'torch' not in sys.modules"
        subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True, timeout=30)

    def test_future_release_is_self_contained_and_hash_verified(self):
        spec = importlib.util.spec_from_file_location('new_release_builder', BENCH / 'tools/build_source_release.py')
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'release'
            builder.build(output)
            metadata = json.loads((output / 'release.json').read_text())
            self.assertIn('hgcal/metrics/partition.py', metadata['sources'])
            self.assertIn('hgcal/data/manifest.py', metadata['sources'])
            subprocess.run(['shasum', '-a', '256', '-c', 'SHA256SUMS'], cwd=output / 'code', check=True,
                           capture_output=True, timeout=60)
            import tarfile
            import hashlib
            archive = output / metadata['archive']
            self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), metadata['archive_sha256'])
            extracted = Path(directory) / 'extracted'
            extracted.mkdir()
            with tarfile.open(archive) as tar:
                self.assertTrue(all(not member.name.startswith('/') and '..' not in Path(member.name).parts
                                    and member.isfile() for member in tar))
                tar.extractall(extracted)
            subprocess.run(['shasum', '-a', '256', '-c', 'SHA256SUMS'], cwd=extracted, check=True,
                           capture_output=True, timeout=60)
            for command in ('pure-clue', 'max-geo-clue'):
                result = subprocess.run([sys.executable, '-I', str(extracted / 'run.py'), command, '--help'],
                                        cwd=directory, capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            subprocess.run([sys.executable, '-I', str(extracted / 'run.py'), 'test'], cwd=directory,
                           check=True, capture_output=True, text=True, timeout=240)


if __name__ == '__main__':
    unittest.main()
