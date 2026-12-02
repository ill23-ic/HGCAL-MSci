from pathlib import Path
import sys

ROOT = next((parent for parent in Path(__file__).resolve().parents
             if (parent / 'hgcal/metrics/__init__.py').is_file()), None)
if ROOT is None:
    raise ImportError('Missing root hgcal package; rebuild the complete source release')
sys.path.insert(0, str(ROOT))

from hgcal.metrics import METRICS_VERSION
from hgcal.metrics.embedding import normalize, sample_pairs, cosine_scores
from hgcal.metrics.energy import fragmentation
from hgcal.metrics.matching import event_metrics
from hgcal.metrics.partition import partition_scores
from hgcal.metrics.summary import summarize


def package_sources():
    return {str(path.relative_to(ROOT)): path for path in sorted((ROOT / 'hgcal').rglob('*.py'))
            if not path.is_symlink() and '__pycache__' not in path.parts}


def scoring_provenance(truth_cut, reco_cut):
    from io_utils import sha256
    return dict(metrics_version=METRICS_VERSION,
                protocol=dict(name='benchmark-compatible', ari_rejected='singletons',
                              pair_rejected='never-positive', undefined='none',
                              truth_cut=truth_cut, reco_cut=reco_cut,
                              matching_energy='retained-labelled-lcs',
                              matching='maximum-eligible-cardinality-then-shared-energy',
                              legacy_truth_fraction=.7, legacy_squared_energy_score_threshold=.2,
                              ari_aggregation='event-mean', ratio_aggregation='pooled-counts',
                              pair_sampling='historical-stable-label-order; configured seed and pair limit',
                              average_linkage_evaluator='frozen benchmark evaluate.py'),
                source_sha256={name: sha256(path) for name, path in package_sources().items()})
