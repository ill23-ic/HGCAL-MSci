# Transformer schedule study — 23 November 2026

> Paths updated on 27 November 2026. Run commands from the benchmark root
> (the directory containing `run.py`). For deployment, set `CODE` to a new
> structured release directory; see [deployment](DEPLOYMENT.md). Scientific
> evidence and verification limits below retain their recorded dates.

This adds a separate Transformer-only entry point alongside the archived paired
benchmark. It does not change `train.py`, `models.py`, `data.py`, `evaluate.py`, or
the old launch scripts. The successful reference used **zero dropout**; the old
local `uncapped100.py` helper uses 0.1 and must not launch these experiments.

## Critique and revised experiment

The previous plan spent 40 epochs reproducing a known control. A five-epoch
replay (61–65), checked against the stored losses, learning rates, batch-order
hashes and optimizer-update counts, is a cheaper implementation check. Exact
CPU resume tests additionally compare every model tensor, AdamW moment and
scheduler field against uninterrupted training. A short GPU replay cannot prove
that every later GPU update will be bitwise identical; it is a practical control.

The initial study tests two continuation schedules, not a broad hyperparameter
sweep. Both restore the same epoch-60 weights and AdamW state, use the frozen
uncapped manifest, and retain all reference settings. The 100-epoch reference
already supplies the original schedule's final result. Its learning rate at
epoch 60 is approximately 1.13e-4, so the candidate rates are modest steps down,
rather than a restart to the 3e-4 peak.

| Action | Training | Added updates in the reference dataset | Estimate on L40S |
| --- | --- | ---: | ---: |
| `control` | Replay epochs 61–65 with the original 100-epoch cosine | 5,000 | 8.3 min |
| `audit` | Re-evaluate available original milestones and `best.pt` on validation | 0 | Profile inference/clustering |
| `hold1e4` | Epochs 61–90 at 1e-4; linear cooldown through 100 | 40,000 | 66.5 min |
| `hold3e5` | Epochs 61–90 at 3e-5; same cooldown | 40,000 | 66.5 min |
| `extend150` | Fork a held-rate epoch-90 checkpoint; hold through 140 and cool through 150 | 60,000 | 99.7 min |

The first three training jobs total about **2.35 GPU-hours**, excluding scans,
checkpoint I/O and reconstruction monitoring. PBS requests deliberately allow
more time. The extension is submitted separately after reviewing results.

The actual schedule is specified in optimizer updates using the frozen batches,
including skipped batches with no positive anchors. Warmup is not restarted.
The original train configuration is retained as inherited provenance; actual
branch start/end epochs and schedules live in `study.json` and each checkpoint's
`study` field. A 150-epoch branch is therefore explicitly identified even though
its inherited reference configuration records the original 100-epoch horizon.

This continuation experiment cannot establish whether a different schedule
from initialization, a different learning-rate range or a much larger training
budget would improve further. Failure to pass the practical screen is not proof
of convergence. Seed confirmation and any fresh-training studies follow review.

## Integrity and evaluation

- `transformer_study_plan.json` pins the reference configuration, manifest and
  six core source hashes from the verified bundle. Runtime versions and, for
  GPU actions, GPU identity must match the original run.
- The original run is read-only. Every output folder must be new. No EdgeConv
  model is instantiated. The dataset scan opens only train and validation
  payloads; the audit opens only validation. Reading the existing manifest does
  not open the test payloads.
- Initial continuations require a **completed epoch-60** checkpoint. The long
  continuation requires a held-rate **epoch-90** checkpoint and its saved
  `best_through_epoch_090.pt`; it never imports a best checkpoint selected after
  that fork. Partial-epoch checkpoints are rejected.
- A successful control `PASS.json` is required before held-rate training. It is
  bound to the source path, manifest, plan hash and runner hash. After changing
  the runner or plan, use a new cohort and replay the control again.
- Loss and LR are logged each epoch. Every 100 updates, diagnostics record the
  pre-clipping gradient norm, whether clipping occurred and relative weight
  update size. Clipping frequency is a sampled estimate, not every-update data.
- Every ten epochs, monitoring uses the same deterministic 256-event subset,
  balanced across represented truth multiplicities. Both the original cutoff
  grid and fixed cutoff 0.05 are scored. The subset does not choose checkpoints.
- Each candidate's best-validation-loss and terminal checkpoints are evaluated
  on all 1,200 validation events. The primary comparison retains the historical
  best-loss selection rule. The original checkpoint audit is exploratory and
  must not silently change that primary rule after seeing results.
- Pair-sampling seed remains 42. New training seeds, if implemented later, must
  be independent of LC selection and evaluation sampling.
- `summarize_transformer_study.py` reports paired event intervals and a practical
  screen: at least 0.005 ARI gain with no efficiency loss, or one percentage point
  efficiency gain with no ARI loss, allowing at most one purity point loss.
  These are prioritization thresholds. Event bootstrap intervals exclude
  training-seed variability and selection uncertainty. No test results are used.

## Upload from the Mac

Run locally, from the benchmark folder:

```bash
# From this checkout's benchmark root; choose a NEW delivery directory.
python run.py release --output /ABSOLUTE/NEW_DELIVERY
# Review NEW_DELIVERY/README.md and its upload helper before any transfer.
```

The release contains the complete structured source tree in a new directory.
Set `CODE` to the directory printed by its helper. Historical result paths remain
explicit inputs; do not replace an existing HPC working tree. If a pinned core
hash fails, inspect the mismatch before choosing any source version.

## Print HPC information first

Run on the CX3 login node and return the complete output:

```bash
cd "$CODE"  # new structured release directory, not the historical working tree
bash scripts/hpc/inspect_transformer_study.sh 2>&1 | tee /tmp/transformer-study-preflight.txt
```

This loads/checks the existing environment and prints source identity, manifest,
event counts and checkpoint metadata/hashes. It does not submit jobs, create
training outputs or read dataset payloads. If needed, set `HGCAL_PYTHON` to the
existing working interpreter before running it. It must use the original
PyTorch 2.1.2 / NumPy 1.25.1 / SciPy 1.11.1 environment. If `epoch_060.pt` is
missing, stop and inspect available checkpoints; never substitute `best.pt`.

## Staged execution after preflight review

From the same HPC folder:

```bash
# Stage 1: submit only the short control replay.
bash scripts/hpc/submit_transformer_study.sh control results/transformer-study-20261123a --dry-run
bash scripts/hpc/submit_transformer_study.sh control results/transformer-study-20261123a
```

After the control job completes, inspect `control/PASS.json` and its log. Only
then submit the audit and two held-rate jobs:

```bash
bash scripts/hpc/submit_transformer_study.sh screen results/transformer-study-20261123a --dry-run
bash scripts/hpc/submit_transformer_study.sh screen results/transformer-study-20261123a
```

Each action has a durable submission reservation to prevent duplicate jobs.
If a submission fails, inspect `jobs.tsv`; do not blindly rerun the same action.
No extension is submitted by `screen`. To summarize completed results, use the
same module/interpreter as the preflight:

```bash
source scripts/hpc/setup_cx3.sh
load_benchmark_environment check
"$benchmark_python" -u run.py study-summary results/transformer-study-20261123a
```

Review `comparison.json`, the original checkpoint audit, full validation tables
and learning curves. If a candidate merits the longer run, explicitly choose
its pre-cooldown checkpoint (example uses `hold1e4`):

```bash
export HGCAL_STUDY_PARENT="$PWD/results/transformer-study-20261123a/hold1e4/transformer/epoch_090.pt"
bash scripts/hpc/submit_transformer_study.sh extend results/transformer-study-20261123a --dry-run
bash scripts/hpc/submit_transformer_study.sh extend results/transformer-study-20261123a
```

## Local verification

With Python 3.11+ and PyTorch, NumPy and SciPy installed:

```bash
python run.py test -v
bash -n scripts/hpc/inspect_transformer_study.sh scripts/hpc/run_transformer_study.pbs scripts/hpc/submit_transformer_study.sh
```

The fixtures use small CPU models and synthetic data. Passing them validates
implementation behavior; it does not establish GPU reproducibility, checkpoint
availability or a physics performance improvement.
