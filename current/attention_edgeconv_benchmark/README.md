# HGCAL encoder benchmark

Matched Transformer–DynamicEdgeConv training and controlled embedding/readout experiments.
Start with the [experiment guide](docs/COMPLETE_RUNS.md) for the current run menus and
[scientific methodology](docs/BENCHMARK.md) for data, loss and metric definitions.
For the requested uncapped epoch/dimension/depth study, use the
[27 November audit and launch guide](docs/TONIGHT_RUNS.md).

## Layout

```text
attention_edgeconv_benchmark/
├── run.py                    # One launcher for training, evaluation and tools
├── src/                      # Reusable model, data, training and evaluation modules
├── configs/                  # Registered experiment plans and frozen source hashes
├── tests/                    # CPU regression and synthetic end-to-end checks
├── scripts/
│   ├── hpc/                  # PBS jobs, environment checks and submission helpers
│   ├── sweeps/               # First historical sweep recipes
│   └── sweeps_round2/        # Second historical sweep recipes
├── tools/                    # Source-only release builder
├── docs/                     # Methodology, experiment guides and migration records
└── requirements-cx3.txt       # Existing HPC fallback dependency pins
```

The `src/` modules retain their established filenames and standalone imports.
This is a research application; no package installation is needed. `run.py` adds
the source directory to the import path and forwards arguments to each entry point.
The six source files pinned by the continuation study remain byte-identical.
See [architecture](docs/ARCHITECTURE.md) for module responsibilities and dependencies.

## Commands

Use an existing Python environment with the recorded dependencies. From this directory:

```bash
python run.py --help
python run.py experiments --help
python run.py jobs --help
python run.py test -v
```

| Command | Purpose |
|---|---|
| `benchmark` | Original paired training and checkpoint evaluation |
| `experiments` | Controlled training/resume and frozen average-linkage/CLUE readout |
| `jobs` | Generate JSON specifications or execute one reviewed specification |
| `profile` | Bounded resource pilot in an authorised allocation |
| `tonight` | Uncapped 60/100/150 epochs, dimensions 2–32 and depths 2–6; ranked plans and bounded submission |
| `study` / `study-summary` | Source-pinned Transformer continuation and reporting |
| `uncapped` | Uncapped pilot and paired 100-epoch workflow |
| `timing` / `diagnostics` / `plot` | Timing, latent diagnostics and saved comparison plots |
| `release` | Build a complete source-only deployment archive |
| `test` | Run CPU regression tests |

Arguments after the command are forwarded unchanged. For example, the earlier
`python next_experiments.py train ...` becomes `python run.py experiments train ...`.
For low-level use, `python src/next_experiments.py ...` remains available.

## HPC and reproducibility

Submit from the benchmark root so results remain under its existing `results/` default.
Submission helpers live under `scripts/hpc/`; their dry-run and duplicate-prevention
behaviour is retained. No job is submitted by opening this repository or reading a guide.

Use the [deployment guide](docs/DEPLOYMENT.md) to build a new source-only release.
The archive preserves this same directory layout. Existing historical releases,
checkpoints, run configurations, results and the separate HPC working tree are unchanged.
Historical remote result paths are inputs, not instructions to reorganise those directories.

The [documentation index](docs/README.md) separates the current implementation guide
from earlier studies. The [path map](docs/REORGANISATION.csv) records all 61 moves from
commit `5a06c48`, including pre-adaptation hashes.

The organisation follows the separation of models/losses/evaluation in
[KingL0ui5/HGCAL](https://github.com/KingL0ui5/HGCAL) and source/configuration/scripts/docs
in [CaloEmbed](https://github.com/mmarriot/CaloEmbed), reviewed on 27 November 2026.
No reference source or dependencies were copied into this benchmark.

For pure CLUE and both Max GeoTransformer variants matched to the archived uncapped100 cohort, see [FOUR_MODEL_RUNS.md](docs/FOUR_MODEL_RUNS.md). Commands: `pure-clue`, `max-geo-clue`, `v3-index`.
