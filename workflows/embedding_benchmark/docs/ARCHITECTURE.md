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
| Experiment entry points | `benchmark.py`, `next_experiments.py`, `experiment_job_specs.py`: original run, controlled runs and JSON job plans |
| Uncapped Transformer sweep | `uncapped_transformer_sweep.py`: ranked epoch/dimension/depth plans, profiling and bounded PBS lanes |
| Training diagnostics | `run_diagnostics.py`: fixed-event embedding snapshots and geometry during training |
| CLUE comparison routes | `run_pure_clue.py`, `run_max_geo_clue.py`, `run_spatial_clue.py`, `clue_comparison_runs.py`: raw-coordinate controls, frozen embeddings, Max variants, the SpatialTransformer (`spatial_transformer.py`) and the eta-phi Transformer (`run_eta_phi_clue.py`, `eta_phi_transformer.py`) |
| Eval outputs | `eval_outputs.py`: multiplicity-stratified reconstruction metrics and plots from exported shards, using `hgcal/metrics/` and `hgcal/clustering/` |
| Comparison exports | `comparison_export_index.py`: validation and indexing of completed routes |
| Historical studies | `transformer_study.py`, `summarize_transformer_study.py`, `uncapped100.py`: continuation replay and uncapped study |
| Analysis and profiling | `latent_diagnostics.py`, `compare_timing.py`, `plot_comparison.py`, `profile_training_resources.py` |

PBS wrappers call the same `run.py` commands from the benchmark root. Submission
helpers keep their reservations and job receipts. `tools/` packages the same
source/config/scripts/docs/tests layout; it never contacts HPC by itself.

## Frozen source contract

`configs/transformer_study_plan.json` still pins the original `train.py`, `models.py`,
`evaluate.py`, `metrics.py`, `data.py` and `io_utils.py` hashes. These files moved
into `src/` without edits. The continuation runner reads the relocated plan and
verifies those source files before replay. New control receipts hash the current
runner; a pre-refactor control receipt must not be reused with a changed runner.

Exact controlled-run resume checks the full filename-to-hash table from
`next_experiments.provenance()`. That table includes `next_experiments.py`,
`advanced_experiments.py` and `run_diagnostics.py`. The final naming pass preserves
all 13 recorded filenames and source bytes, plus the continuation runner and its
pinned plan. The descriptions above give each of these modules a clear entry in
the code map. Runtime versions and other resume conditions still apply.

Use the original frozen release for a sweep plan tied to its `SHA256SUMS`, and
build a fresh source-only release for new plans. Old plans and run metadata
continue to refer to the packaged files from their original campaigns.

No model equations, objective reductions, clustering rules, split seeds or metric
definitions were changed by this cleanup. Old flat-file commands and deployment
recipes are replaced by the common launcher and complete structured releases.
