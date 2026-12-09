# HGCAL shower clustering

Compare learned layer-cluster embeddings and clustering methods for HGCAL.
Choose a workflow by its input and operation:

| Workflow | What it does | Code |
|---|---|---|
| **Embedding benchmark** | Compare Transformer, DynamicEdgeConv, Max GeoTransformer and SpatialTransformer embeddings; evaluate average-linkage and CLUE readouts; includes pure-CLUE controls | [workflows/embedding_benchmark/](workflows/embedding_benchmark/) |
| **Raw CLUE baseline** | Run pinned external CaloEmbed CLUE on raw HDF5 coordinates, without training | [workflows/raw_clue_baseline/](workflows/raw_clue_baseline/) |
| **Learned coordinates + CLUE** | Train local-attention 3D coordinates with margin loss, then cluster with hard CLUE | [workflows/learned_coordinates_clue/](workflows/learned_coordinates_clue/) |

## Start here

From repository root, create the pinned environment with uv (`torch 2.1.2`,
`numpy 1.25.1`, `scipy 1.11.1`, Python 3.11) or use an existing suitable one:

```bash
uv sync --frozen
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/ty check
python run.py --help
python run.py embedding --help
python run.py embedding train-pair --help
python run.py embedding uncapped-sweep --help
python run.py embedding spatial-clue --help
python run.py embedding eval-outputs --help
python run.py raw-clue --help
python run.py learned-clue --help
python run.py embedding test -v
```

The root menu needs only standard-library Python. Each workflow needs its recorded
dependencies; opening help does not install them. The launcher preserves your
working directory: relative input/output paths are relative to where you launch
it. Existing PBS/source-release recipes start from workflows/embedding_benchmark/.

## Repository map

```text
HGCAL-MSci/
├── run.py                          # One workflow menu
├── hgcal/
│   ├── clustering/                  # Agglomerative clustering on embeddings
│   ├── data/
│   └── metrics/
├── workflows/
│   ├── embedding_benchmark/         # Main encoder/readout comparisons
│   ├── raw_clue_baseline/           # Raw HDF5 coordinates → external CLUE
│   └── learned_coordinates_clue/    # Local attention → 3D coordinates → CLUE
├── archive/
│   ├── grouping_lab/
│   │   ├── hgcal_lab/
│   │   └── hgcal_eval/
│   ├── clueeee_reproduction/       # Original wrapper, historical notebook and notes
│   └── grouping_lab_experiments/   # Earlier development-machine scripts
└── docs/                           # Code map, development history and path maps
```

The embedding benchmark has its own models, data, training and metrics. The raw
and learned-coordinate workflows now use hgcal/data/; their prediction-store and
local-attention code live inside the respective workflow. archive/grouping_lab/hgcal_lab/ and
archive/grouping_lab/hgcal_eval/ remain intact for the historical grouping-lab command. Existing
workflow evaluators still have different scientific contracts. See the [code map](docs/CODE_MAP.md)
for dependencies and [development history](docs/DEVELOPMENT_HISTORY.md) for build
versus commit dates.

## Shared metrics

The new root [hgcal/metrics/](hgcal/metrics/) package contains callable partition,
shower-matching, energy and embedding metrics. Raw CLUE uses its CaloEmbed-equivalent
scorers; learned coordinates uses its pair metrics; new Max/pure-CLUE comparisons
use its benchmark-compatible scores. Historical results and frozen source releases
retain their original implementations. The 13 controlled-resume sources and
P0/P1/P2 release callers are deliberately preserved byte-for-byte. No environment installation is required when calling it from
repository root with the existing NumPy/SciPy environment.

```python
from hgcal.metrics import evaluate_event

result = evaluate_event(truth, reco, lc_energy, truth_cut=0.7, reco_cut=0.5)
```

Save `result['metrics_version']` and `result['protocol']` with the metric values.
The return also contains per-truth fragmentation and per-reco mixing tables.
These tables contain NumPy values; use the workflow's array-aware result writer.
This interface scores a single event; it does not select or tune a readout.

Each metric lives in its own flat module whose docstring states the exact
definition, thresholds and undefined-value policy. `catalog.py` lists every output
key with its module, function, family and one-line definition;
`tests/metrics/test_catalog.py` fails if a metric module or an `evaluate_event`
key is not catalogued. Purity, efficiency, contamination and reco/truth ratio exist
in several families with different definitions; output keys carry the family
prefix (`benchmark_`, `caloembed_`, `reco `), so check `catalog.by_family()` before
comparing numbers across workflows.

| Family | Modules | Output keys |
|---|---|---|
| Partition | `ari.py`, `pair_scores.py` | `ari`, `pair_precision`, `pair_recall`, `pair_f1` |
| Benchmark matching | `shower_matching.py` | `benchmark_matching_*`, `benchmark_legacy_*`, `benchmark_reco_truth_ratio` |
| CaloEmbed | `caloembed_purity.py`, `caloembed_efficiency.py`, `caloembed_number_ratio.py` | `caloembed_*` |
| Energy | `energy_completeness.py`, `rejected_energy.py`, `fragmentation.py`, `energy_ceiling.py` | `energy_*`, `rejected_energy_fraction_*`, fragmentation tables |
| Embedding | `knn_purity.py`, `pair_roc_auc.py` | `cosine_knn_purity`, `cosine_roc_auc` |
| Reconstruction (eval-outputs) | `reco_counts.py` | `reco efficiency`, `reco purity`, `reco multiplicity ratio` |
| Latent geometry (eval-outputs) | `latent_spread_ratio.py`, `latent_cosine_ratio.py` | spread and cosine ratios, per dimension and on input positions |
| Shower distances (eval-outputs) | `shower_distances.py` | median inter-shower distance, Q99 intra-shower distance, margin and ratio |

- Partition: rejected labels are singletons or one group for ARI; `none`, `nan` or
  `zero` for undefined scores. Pair scores never count rejected LCs as positive.
- Benchmark matching: one-to-one, maximising eligible cardinality then shared
  energy, on truth-labelled LC energy only, plus the legacy 70% and
  squared-energy scores. `event_metrics()` and `summary.summarize()` keep the
  frozen benchmark field names; `evaluate_event` adds the `benchmark_` prefix.
- CaloEmbed: independent implementation of the pinned recipe. Purity uses
  squared-energy overlap and a strict score threshold; efficiency combines all
  qualifying reco objects pointing to each CP over that CP's retained LC energy.
  Pass the complete `cp_energies` vector, including CPs with no LCs, and valid
  nonnegative CP indices for every LC; `caloembed_` keys appear only then.
- Energy: completeness/contamination are averaged over truth showers on labelled
  LCs; rejected energy needs an explicit all-LC or labelled-LC denominator.
  Effective fragment counts are conditional on assigned energy.
- Embedding: recall@k preserves the input dtype and uses a `1e-12` norm floor;
  kNN purity uses float64 and replaces zero norms only by default.
- Reconstruction: counts pooled over events. A sim shower is matched when one
  reco cluster holds at least 70% of its energy; a reco cluster is pure when its
  impurity is below 0.8. `load_metrics()` renames the pre-1.1.0 keys
  `efficiency`, `purity` and `multiplicity ratio` when reading older files.

Support modules: `validation.py` (input checks and `fraction`), `geometry.py`
(per-event centroids, spreads and cosines), `multiplicity.py` and
`multiplicity_plots.py` (binning by truth multiplicity, JSON and plots; plots need
matplotlib and seaborn) and `summary.py` (event means, pooled ratios,
benchmark-compatible summaries and paired event bootstrap). Pairing aligns unique,
source-qualified `event_id` values and requires matching `source_sha256` and
`selection_digest` fields. IDs accept integers, nonempty strings and nonempty
tuples or their JSON list equivalents. Differences are right minus left; scores
must be finite. The former family modules `partition`, `matching`, `caloembed`,
`energy`, `embedding` and `reconstruction` remain as re-exports, so existing
imports resolve to the same function objects. `METRICS_VERSION` 1.1.0 marks the
renamed `benchmark_reco_truth_ratio` and `reco ` output keys; values are unchanged.

Parity tests compare against the frozen benchmark, historical grouping metrics,
fragmentation and the clean pinned external CaloEmbed checkout:

```bash
python -m unittest discover -s tests/metrics -v
```

CaloEmbed parity is skipped if the external checkout is absent. Set
`CALOEMBED_PATH` to its location to require the upstream comparison locally.
If found, a wrong commit or tracked modification fails the tests. No upstream
implementation is bundled. All six benchmark core hashes are checked in the
suite; historical sources and average-linkage readout code remain in place.
New benchmark releases include and hash `hgcal/` and can be built with standard-library
Python. P2 and the comparison index can load the benchmark reference without the
shared package. Max average-linkage evaluation and pure-CLUE historical replay
use frozen benchmark scorers.

`hgcal/clustering/agglomerative.py` builds one SciPy linkage per event and cuts it
at a distance threshold (cosine average linkage by default).

## Eval outputs in comparison runs

`pure-clue`, `max-geo-clue` and `spatial-clue` runs finish by writing
`eval_outputs/<route>/` from their exported shards: `*_metrics.json`,
`*_by_multiplicity.png` and `*_report.txt` per clustering (`clue`, the run's
`average_linkage` labels, and `agglomerative` at a fixed threshold), plus
`*_spread_ratio.png`, `*_cosine_ratio.png`, `*_shower_distances.json` and
`*_shower_distances.png` per route. Shower distances follow Fig. 1 of the CML
paper (Marriott-Clarke et al.): 95%-energy shower cores, cosine distance on the
embedding (Euclidean on input positions), Q99 of same-shower pairs, median of
different-shower pairs and their margin; the JSON keeps per-event values. Only truth-labelled LCs
are scored. Pass `--no-eval-outputs` to skip, or produce them for an existing run:

```bash
python run.py embedding eval-outputs --run /path/to/completed/run
```

## Tooling

`pyproject.toml` and `uv.lock` define the environment. ruff formats and lints all
code except `archive/` and the hash-pinned sources listed under `[tool.ruff]`;
those keep their original bytes. ty checks the same files: findings are errors in
code added since type checking was adopted and warnings elsewhere.

## Extracted data and workflow dependencies

`hgcal/data/contract.py` preserves the original lab data contract byte for byte.
`hgcal/data/manifest.py` preserves the `hgcal_lab.selection` RNG namespace and
manifest format, and checks the recorded source hash when the input supplies one.
Raw and learned-coordinate launchers no longer add or import the old packages.
The raw workflow owns `prediction_store.py`; the learned workflow owns
`local_attention.py` including its kNN helper. Both workflows now include
`hgcal/metrics/` in source provenance and transfer closures. Historical package copies remain
unchanged; encoder state dictionaries and prediction shard formats stay compatible.
New raw prediction indexes identify the actual upstream scoring protocol rather
than claiming that grouping-lab ARI was computed.

`python -m unittest discover -s tests -v` checks data/manifests, old/new store
cross-reading, exact encoder outputs and gradients, and isolated source closures
for both workflows. Closure tests export only the paths returned by each runner's
`source_files()` into a temporary directory, then run help without the original
checkout or historical packages. Fresh transfers must include `hgcal/__init__.py`,
`hgcal/data/` and `hgcal/metrics/` alongside the workflow and root launcher.
New benchmark releases include the full `hgcal/` source closure; frozen callers
and existing release archives retain their original implementations.

## Naming and preservation

Name workflows by operation, libraries by responsibility and configurations by
the factor varied. Dates and authorship belong in history/provenance records.
The old current/ and devin/ source categories are replaced by the functional
layout above. See the [1 December path map](docs/history/layout_2026-12-01.csv).

Dated reports, notebooks, run identities and pinned core sources retain their
contents. Ignored environments/runtime material stay in their original locations;
leftover ignored directories under old paths are not alternate source trees.
Nothing moved on HPC. Historical remote paths still identify existing runs.
Deploy a new source-only release or checkout rather than overwriting an HPC
working directory or saved campaign.
