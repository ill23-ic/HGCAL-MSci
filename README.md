# HGCAL shower clustering

Compare learned layer-cluster embeddings and clustering methods for HGCAL.
Choose a workflow by its input and operation:

| Workflow | What it does | Code |
|---|---|---|
| **Embedding benchmark** | Compare Transformer, DynamicEdgeConv and Max GeoTransformer embeddings; evaluate average-linkage and CLUE readouts; includes pure-CLUE controls | [workflows/embedding_benchmark/](workflows/embedding_benchmark/) |
| **Raw CLUE baseline** | Run pinned external CaloEmbed CLUE on raw HDF5 coordinates, without training | [workflows/raw_clue_baseline/](workflows/raw_clue_baseline/) |
| **Learned coordinates + CLUE** | Train local-attention 3D coordinates with margin loss, then cluster with hard CLUE | [workflows/learned_coordinates_clue/](workflows/learned_coordinates_clue/) |

## Start here

From repository root, using an existing suitable environment:

```bash
python run.py --help
python run.py embedding --help
python run.py embedding train-pair --help
python run.py embedding uncapped-sweep --help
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
├── workflows/
│   ├── embedding_benchmark/         # Main encoder/readout comparisons
│   ├── raw_clue_baseline/           # Raw HDF5 coordinates → external CLUE
│   └── learned_coordinates_clue/    # Local attention → 3D coordinates → CLUE
├── shared/
│   ├── hgcal_lab/                  # Contracts, manifests, models and grouping tools
│   └── hgcal_eval/                 # Earlier grouping metrics and result readers
├── archive/
│   ├── clueeee_reproduction/       # Original wrapper, historical notebook and notes
│   └── grouping_lab_experiments/   # Earlier development-machine scripts
└── docs/                           # Code map, development history and path maps
```

The embedding benchmark has its own models, data, training and metrics. The other
two workflows reuse shared/hgcal_lab/, which also uses shared/hgcal_eval/. Their
evaluators have different scientific contracts. See the [code map](docs/CODE_MAP.md)
for dependencies and [development history](docs/DEVELOPMENT_HISTORY.md) for build
versus commit dates.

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
