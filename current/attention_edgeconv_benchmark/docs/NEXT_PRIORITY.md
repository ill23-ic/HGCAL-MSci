# Next priority: plateau scheduling and simple geometry

> Paths updated on 27 November 2026. Run commands from the benchmark root
> (the directory containing `run.py`). For deployment, set `CODE` to a new
> structured release directory; see [deployment](DEPLOYMENT.md). Scientific
> evidence and verification limits below retain their recorded dates.

Prepared 25 November 2026. This second release extends the first experiment
package; the first exported package remains unchanged. No HPC upload, job or
detector-data performance result was produced while preparing this code.

## First priority: an explicit schedule comparison

Generate group `convergence`. It contains two **fresh Transformer training runs**:

| Job | Data | Budget | Policy |
|---|---|---|---|
| uncapped_cosine150 | All LCs | 150 epochs | 5% update warmup, cosine to zero |
| uncapped_plateau150 | Identical raw events/LCs | Up to 150 epochs | Same warmup, held LR, plateau reductions/early stop |

Both use training seed 42, LC-selection seed 42, pair-sampling seed 42, zero
dropout, FP32, batch 8, 3 blocks, 3D output, peak LR 3e-4 and the existing AdamW
implementation. The source manifest pins raw record identities and hashes. This
comparison changes schedule/stopping policy, not initialization or architecture.
It is distinct from the older epoch-60 continuation screen, which remains usable.

Plateau policy is predeclared in config/checkpoints:

- Monitor full-validation event-mean supervised InfoNCE, once per epoch after
  warmup. Warmup uses planned optimizer updates, including the existing handling
  of batches without positive anchors; warmup is not restarted by LR reductions.
- Require an **absolute loss decrease greater than 1e-4** to reset patience.
- After 8 consecutive checks without such improvement, halve LR, with floor 1e-6.
- Allow up to 3 reductions. After the third, allow another complete patience
  window; stop if it still does not improve. Also stop if a requested reduction
  cannot lower LR below the current floor. Always stop at 150 epochs at the latest.
- Best checkpoint still uses strict minimum validation loss, independently of
  the scheduler's meaningful-improvement threshold. No test metric chooses it.

CLI exposes `--schedule`, `--warmup`, `--plateau-patience`, `--plateau-factor`,
`--plateau-min-delta`, `--plateau-min-lr`, `--plateau-max-reductions`.
Choose these before looking at comparison outcomes. Early stopping can save
compute, but an early stop does not prove global convergence.

## Second priority: simple geometry screen

Group `geometry-simple` contains four capped-1028/100-epoch Transformer runs:

| Geometry kind | Attention-logit addition |
|---|---|
| none | Control |
| angular | Learned per-head coefficient × squared chord distance between spatial unit directions |
| angular_z | Same angular term plus learned per-head coefficient × squared delta(z/300) |
| xyz | Existing learned XYZ-difference pair MLP |

New coefficients start at zero, preserving the same baseline model weights and
initial output. They are signed trainable coefficients, not constrained positive
distance penalties. The angular term is origin-to-LC opening direction, not
delta-eta/delta-phi. It is continuous across the phi wrap. At zero XYZ the unit
direction is defined as zero for finite numerical behavior; no physical angular
interpretation is claimed there.

**angular_z is a longitudinal-distance proxy, not layer separation.** The
existing loader has no detector-layer IDs; none are invented from rounded Z.
Use verified detector-layer metadata/mapping before implementing a true layer bias.
No extra LC feature or changed input scaling is introduced.

`--geometry-chunk-size` controls temporary pair construction (default 256).
The final attention bias remains quadratic in LC count; chunking does not remove
that memory cost. Screen capped data before promoting a candidate uncapped.

## Logging, checkpoint compatibility and limits

`advanced_experiments.py` extends the existing loop. The six pinned core files
(`train.py`, `models.py`, `data.py`, `evaluate.py`, `metrics.py`, `io_utils.py`)
remain byte-identical. Existing schedule-study hash checks remain applicable.

New checkpoints record `model_extension`, `schedule_policy` and full scheduler
state. The new readout loader recreates the correct geometry and rejects config
or extension mismatches; old checkpoints still use the archived loader. Use
`next_experiments.py readout` for new geometry checkpoints, since the old
`benchmark.py evaluate` cannot reconstruct their extensions. Fresh initialization
is the default. The complete-run release adds `--resume-from` for completed-epoch
checkpoints under the same horizon/configuration; see `COMPLETE_RUNS.md`.

`loss_curve.csv` logs actual last-update LR, next-update LR, loss, reductions,
optimizer steps, timings and early-stop flags. `gradient_diagnostics.csv` logs
pre-clipping global/per-block gradient norms on update 1 and every 100 updates;
clipping frequency is therefore a sample. `PASS.json` records completed epochs,
stop reason, best-checkpoint epoch and final development evaluation.

Readout still splits validation by raw event ID into calibration/reporting halves.
Checkpoint selection uses all validation loss, so reporting remains **development
validation**, not an untouched final estimate. New schedules/geometry are
experiments, not demonstrated improvements. GPU runtime/memory remain unverified.

## Upload, check and generate jobs

On the Mac, use the helper in this delivery, with your working SSH destination:

```bash
bash /ABSOLUTE/DELIVERY/upload_next_experiments.sh ill23@YOUR_WORKING_LOGIN_HOST
```

It verifies the archive and creates a new remote release directory. It does not
overwrite your working benchmark, touch results or install an environment.

On HPC, set CODE to the release directory printed by the helper:

```bash
cd "$CODE"
export HGCAL_PYTHON=/rds/general/user/ill23/home/HGCAL/HGCAL-MSci/local/venv/bin/python
source scripts/hpc/setup_cx3.sh
load_benchmark_environment check
sha256sum -c SHA256SUMS
"$benchmark_python" run.py test -v

SOURCE=/rds/general/user/ill23/home/HGCAL/attention_edgeconv_benchmark/results/3048859.pbs-8/full-20261121T235345Z-840060f5
DATA=/rds/general/user/ill23/home/HGCAL/CLUEEEE/closeby_layer_clusters
RESULTS=/rds/general/user/ill23/home/HGCAL/attention_edgeconv_benchmark/results
"$benchmark_python" run.py jobs plan --group convergence \
  --source-run "$SOURCE" --data-dir "$DATA" \
  --output-root "$RESULTS/next-convergence-20261125a" \
  --spec-dir "$RESULTS/next-convergence-20261125a-specs"
SPEC="$RESULTS/next-convergence-20261125a-specs/uncapped_cosine150.json"
bash scripts/hpc/submit_next_experiment.sh "$SPEC"           # review only
bash scripts/hpc/submit_next_experiment.sh "$SPEC" --submit  # submit this job only
```

Then select `uncapped_plateau150.json` for its matched schedule comparison.
For geometry, repeat planning with `--group geometry-simple` and new output/spec
directories. JSON specs name every output; duplicates are reserved before PBS
submission. No group automatically submits a sweep. Existing PBS resource request
is 8 hours / 32 GB host memory / one GPU; this is not a measured runtime guarantee.
Keep submission/completion evidence in run_registry.csv as described in the
workspace instructions. For the first package's CLUE/dimension/seed/factorial
workflow, see NEXT_EXPERIMENTS.md.
