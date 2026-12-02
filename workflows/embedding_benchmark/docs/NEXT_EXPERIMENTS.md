# Controlled next experiments — 25 November 2026

> Paths updated on 27 November 2026. Run commands from the benchmark root
> (the directory containing `run.py`). For deployment, set `CODE` to a new
> structured release directory; see [deployment](DEPLOYMENT.md). Scientific
> evidence and verification limits below retain their recorded dates.

Second release adds the plateau schedule and angular geometry variants. Start
with **NEXT_PRIORITY.md** for the new experiments and upload instructions.

This builds on the existing benchmark without changing its six pinned core files.
`next_experiments.py` reuses `TrainingRun`, `Encoder`, checkpoint loading, ARI,
matching, threshold tuning and the existing manifest-record loader. Historical
results/checkpoints are read-only. Each output directory must be new.

## What is included

1. Existing `transformer_study.py`: epoch-60 control replay, held-LR continuations,
   optional epoch-90-to-150 extension. This is **not** a plateau scheduler.
2. Frozen checkpoint readout comparison: cosine average linkage and CPU CLUE on
   unit embeddings, plus an exploratory physical XYZ CLUE baseline.
3. Transformer-only dimension 3/4/8 and depth 2/3/4 job specifications.
4. Uncapped seed 42/43/44 specifications with fixed LC-selection and pair seeds.
5. Missing cap1028/100 and uncapped/60 cells, optionally both encoders.
6. Existing XYZ pair-MLP geometry bias and new angular-only/angular+Z-distance
   biases versus a matched no-bias control. True detector-layer bias requires
   layer IDs absent from the current loader. The new `convergence` group compares
   warmup/cosine against warmup/plateau from initialization (see NEXT_PRIORITY.md).

No group submits automatically. Overlapping controls appear in different groups;
reuse an exactly matching completed control rather than blindly running all groups.

## Scientific protocol and limits

- Zero dropout, FP32, AdamW with matrix-only decay, warmup/cosine, effective batch
  8, width 128, three blocks, three output dimensions unless a declared axis varies.
- `--train-seed` controls initialization, order and training randomness;
  `--selection-seed` controls LCs; `--evaluation-seed` controls sampled AUC pairs.
  The raw file split and readout calibration/reporting event split remain fixed.
- New seed controls are in the new runner, not the archived `benchmark.py`.
  Its original `--seed` semantics are unchanged.
- Each model is initialized from its own seed. New two-model jobs do **not** claim
  the legacy shared-weight initialization: their EdgeConv initialization differs
  from `make_training_runs`. Run a new seed-42 control for claims using this protocol.
- New training loads only train/val payloads. `--reference-run` requires identical
  raw record identities/hashes/order across train/val, even when the training cap
  changes. All development evaluation excludes test payloads.
- Best checkpoint is selected by loss over all validation events, matching the
  old checkpoint criterion. A fixed, label-blind raw-ID half of validation tunes
  cutoffs; the other half reports. **This is development validation, not an
  untouched holdout:** checkpoint selection and historical development used it.
- Compare candidates with the new seed-42 control under the same protocol. Do
  not directly compare new half-validation scores to old full-validation scores.
- For cap comparisons, run readout twice: once with native evaluation cap, once
  with `--evaluation-cap 1028` on each checkpoint and the same raw cohort. This
  distinguishes complete recipes from training-cap effects on a common LC set.
  `--evaluation-cap 0` can also evaluate capped-trained weights on all LCs.
  All evaluations log the requested population and raw record hashes.
- `--train-events`/`--val-events` are fixture/smoke limits, not scientific full-run
  settings. Do not compare a limited run with the full benchmark.
- Microbatching is optional; default retains batch-8 forward passes. It can reduce
  memory but changes numerical accumulation. Record it consistently in comparisons.

## CLUE implementation

The new CPU prototype follows the density / nearest-higher / seed-outlier /
follower procedure in [Rovere et al., section 2.2](https://doi.org/10.3389/fdata.2020.591315).
Like the existing local reference, it uses a flat density kernel including self
and lower-index tie breaking for equal densities. Radius boundaries are inclusive;
seed/outlier separation uses strict `>`. It uses cKDTree neighbourhood queries
instead of the paper's fixed grid, and follower expansion rather than a dense
pairwise matrix. Unit weights are default; energy weights require an explicitly
chosen density grid (`--weights energy --rhoc ...`, in input energy units).

Euclidean chord distance on unit embeddings satisfies d² = 2(1-cosine). Latent
`dc` values are chord distances, not average-linkage cosine thresholds. Each
representation tunes its own archived grid on the same calibration events.
Default grids are a pilot, not evidence of an optimal readout; inspect boundary
winners before widening a predeclared follow-up grid.

Physical XYZ applies to all selected LayerClusters in original input coordinate
units. It is an exploratory 3D clustering baseline, **not** the production 2D
per-layer hit-clustering/reconstruction chain. The previous dense CLUE reference
is left intact; this is a new prototype with explicit semantics.

Recorded CLUE timings include index construction and cluster assignment. They
exclude inference, transfer, normalization and I/O, are single-pass CPU samples,
and do not establish production or end-to-end latency. No GPU CLUE or improved
physics performance has been demonstrated by the fixture tests.

## Upload and remote checks

The delivery includes a self-contained source archive and an upload helper. It
installs into a **new** `HGCAL/experiment_code/next-experiments-...` directory; it
does not overwrite the divergent remote benchmark or copy environments/data.
Use your configured SSH login destination, not a guessed login host:

```bash
bash /ABSOLUTE/DELIVERY/upload_next_experiments.sh ill23@YOUR_WORKING_LOGIN_HOST
```

The helper prints the release path. On HPC, use that path as CODE below:

```bash
CODE=/rds/general/user/ill23/home/HGCAL/experiment_code/RELEASE_NAME
cd "$CODE"
export HGCAL_PYTHON=/rds/general/user/ill23/home/HGCAL/HGCAL-MSci/local/venv/bin/python
source scripts/hpc/setup_cx3.sh
load_benchmark_environment check
sha256sum -c SHA256SUMS
"$benchmark_python" run.py test -v
```

This uses the existing environment in check mode, with no installation. Module /
import failure needs inspection. Local tests used different package versions and
cannot prove GPU or archived-runtime compatibility.

## First training job: existing continuation control

```bash
export HGCAL_STUDY_SOURCE=/rds/general/user/ill23/home/HGCAL/attention_edgeconv_benchmark/results/3048859.pbs-8/full-20261121T235345Z-840060f5
export HGCAL_DATA_DIR=/rds/general/user/ill23/home/HGCAL/CLUEEEE/closeby_layer_clusters
bash scripts/hpc/inspect_transformer_study.sh
# If inspection confirms the exact source, runtime and completed epoch_060.pt:
bash scripts/hpc/submit_transformer_study.sh control /rds/general/user/ill23/home/HGCAL/attention_edgeconv_benchmark/results/next-schedule-20261125a --dry-run
bash scripts/hpc/submit_transformer_study.sh control /rds/general/user/ill23/home/HGCAL/attention_edgeconv_benchmark/results/next-schedule-20261125a
```

Inspect control/PASS.json before the `screen` stage. See TRANSFORMER_STUDY.md for
the staged screen and extension commands. Never substitute best.pt for epoch 60.
The known divergent remote study runner has not been reconciled; the new release
contains the locally tested runner and does not replace the remote version.

## Generate and submit one new experiment

```bash
SOURCE=/rds/general/user/ill23/home/HGCAL/attention_edgeconv_benchmark/results/3048859.pbs-8/full-20261121T235345Z-840060f5
DATA=/rds/general/user/ill23/home/HGCAL/CLUEEEE/closeby_layer_clusters
RESULTS=/rds/general/user/ill23/home/HGCAL/attention_edgeconv_benchmark/results
"$benchmark_python" run.py jobs plan --group dimensions \
  --source-run "$SOURCE" --data-dir "$DATA" \
  --output-root "$RESULTS/next-dimensions-20261125a" \
  --spec-dir "$RESULTS/next-dimensions-20261125a-specs"
SPEC="$RESULTS/next-dimensions-20261125a-specs/dim3.json"
bash scripts/hpc/submit_experiment_spec.sh "$SPEC"          # prints exact argv only
bash scripts/hpc/submit_experiment_spec.sh "$SPEC" --submit # submits this one job
```

Groups: `readout`, `dimensions`, `seeds`, `factorial`, `depth`, `geometry`,
`convergence`, `geometry-simple`.
For readout the source must have the requested checkpoints (default both models).
For a Transformer-only source, edit the generated JSON model list accordingly.
After inspecting the pilot, adjust the readout grid in a **new** JSON/output path.
The PBS default is an 8-hour allocation with 32 GB host memory and one GPU; this
is a resource request, not a promised runtime. Use a small readout pilot before
large uncapped scans. Seed runs still need checkpoint/manifest checks; planning
only verifies that the source manifest and data directory exist.

Example common-population readout on a completed new Transformer run:

```bash
"$benchmark_python" run.py experiments readout --source-run "$RESULTS/next-dimensions-20261125a/dim3" \
  --data-dir "$DATA" --output "$RESULTS/dim3-common1028-readout" \
  --models transformer --evaluation-cap 1028 --device cuda
```

Run the command inside an allocated GPU job (or put its argv into a new JSON job
specification). Do not launch training or GPU inference on a login node.
JSON specs, per-job receipts/logs, config and source hashes, manifests and PASS
files record evidence; they do not implement automatic scheduler reconciliation
or updates to the workspace run registry. Maintain run_registry.csv after actual
submission/completion evidence. No HPC job was submitted in preparing this code.
