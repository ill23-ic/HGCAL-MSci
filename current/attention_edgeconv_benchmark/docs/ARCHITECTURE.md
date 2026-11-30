# Source architecture

`run.py` selects an entry point in `src/` and forwards its arguments. The source
directory stays flat because its modules are small, mutually reused, and the
continuation study pins the original core source bytes. Tests, configurations,
batch orchestration and documentation are separated from executable source.

| Responsibility | Modules in `src/` |
|---|---|
| Data and identities | `data.py`, `io_utils.py`: splits, event/LC selection, batching, manifests and atomic output |
| Models and original loss | `models.py`: Transformer, DynamicEdgeConv, geometry and supervised contrastive objective |
| Training | `train.py`: matched optimisation, scheduling, checkpoints and interruption handling |
| Evaluation and clustering | `evaluate.py`, `metrics.py`, `clue_readout.py`: frozen inference, linkage, CLUE and metric definitions |
| Controlled extensions | `advanced_experiments.py`, `embedding_objectives.py`: geometry/scheduler variants, objective adapters and resume |
| Experiment entry points | `benchmark.py`, `next_experiments.py`, `next_experiment_jobs.py`: original run, controlled runs and JSON job plans |
| Requested uncapped study | `tonight_runs.py`: ranked epoch/dimension/depth plans, pilot and bounded PBS lanes; `run_diagnostics.py`: fixed-event snapshots and geometry |
| Historical studies | `transformer_study.py`, `summarize_transformer_study.py`, `uncapped100.py`: continuation replay and uncapped study |
| Analysis and profiling | `latent_diagnostics.py`, `compare_timing.py`, `plot_comparison.py`, `profile_next_run.py` |

PBS wrappers call the same `run.py` commands from the benchmark root. Submission
helpers keep their reservations and job receipts. `tools/` packages the same
source/config/scripts/docs/tests layout; it never contacts HPC by itself.

## Frozen source contract

`configs/transformer_study_plan.json` still pins the original `train.py`, `models.py`,
`evaluate.py`, `metrics.py`, `data.py` and `io_utils.py` hashes. These files moved
into `src/` without edits. The continuation runner reads the relocated plan and
verifies those source files before replay. New control receipts hash the current
runner; a pre-refactor control receipt must not be reused with a changed runner.

New controlled-run provenance retains the logical source filenames and hashes.
An existing run whose recorded sources differ is still rejected for exact resume;
reorganisation does not weaken that guard or rewrite historical metadata.

No model equations, objective reductions, clustering rules, split seeds or metric
definitions were changed by this cleanup. Old flat-file commands and deployment
recipes are replaced by the common launcher and complete structured releases.
