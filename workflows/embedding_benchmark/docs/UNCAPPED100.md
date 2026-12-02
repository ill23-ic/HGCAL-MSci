# Uncapped 100-epoch paired run

> Paths updated on 27 November 2026. Run commands from the benchmark root
> (the directory containing `run.py`). For deployment, set `CODE` to a new
> structured release directory; see [deployment](DEPLOYMENT.md). Scientific
> evidence and verification limits below retain their recorded dates.

One PBS job first settles batching with an uncapped memory/runtime pilot, then
starts a fresh Transformer + DynamicEdgeConv run on the same allocated GPU.
There is no separate 60-epoch job.

| Setting | Value |
| --- | --- |
| Epochs / LC cap | 100 / 0 (all LCs in every split) |
| Encoder blocks / hidden width | 3 / 128 |
| Output dimension / Transformer heads | 3 / 8 |
| EdgeConv neighbours | 24 |
| Temperature / dropout | 0.1 / 0.1 |
| AdamW peak LR / matrix weight decay | 0.0003 / 0.01 |
| Warmup / decay / gradient clip | 5% / cosine to zero / norm 1.0 |
| Effective batch / seed / precision | 8 events / 42 / FP32 |
| GPU microbatch | Chosen by the pilot from 8, 4, 2, 1 events |
| Retained milestones | Epochs 20, 40, 60, 80, 100, plus `best.pt` and `last.pt` |

## Upload from your Mac

```bash
# From this checkout's benchmark root; choose a NEW delivery directory.
python run.py release --output /ABSOLUTE/NEW_DELIVERY
# Review NEW_DELIVERY/README.md and its upload helper before any transfer.
```

## Submit from your CX3 terminal

```bash
cd "$CODE"  # new structured release directory, not the historical working tree
export HGCAL_MODULE=PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
export HGCAL_PYTHON="$HOME/HGCAL/HGCAL-MSci/local/venv/bin/python"
export HGCAL_UNCAPPED_WALLTIME=24:00:00

bash scripts/hpc/submit_uncapped100.sh --dry-run
bash scripts/hpc/submit_uncapped100.sh

qstat -u ill23
```

This submits exactly one job, named `hgu100`. The job requests one GPU, four
CPUs, 24 GB **host RAM**, and the specified walltime. GPU capacity is measured
inside the allocation. The 24-hour request is an allowance, not a measured
runtime prediction; override it to suit the queue's limits.

Each submission creates a fresh job. The exact job ID is saved in
`results/uncapped100-*/jobs.tsv`; inspect existing receipts before submitting
again.

## What the pilot measures

1. Scan every **training and validation** event uncapped. Test records are not
   opened by the pilot. Record original event identities and source fingerprints.
2. Stress-test the largest eight train events and largest eight validation
   events. Populate both encoders' AdamW states before measuring peak GPU memory.
3. Measure training updates on a fixed random sample of up to 64 train events,
   validation loss on up to 32 validation events, and inference plus validation
   cutoff/clustering work on the largest validation events.
4. Try microbatches 8, 4, 2, 1 in that order, each in a fresh spawned process.
   Choose the first that passes with estimated peak device usage at most 80%
   of capacity. OOM or insufficient headroom tries the next smaller candidate.
   Other errors, worker failures and timeouts stop the job. Each candidate has
   a ten-minute timeout.
5. Save the selected microbatch and timing/memory report, discard all pilot
   weights and optimizer state, and start the real run in a fresh interpreter
   on the same allocation. If microbatch 1 fails, no training job starts.

The pilot's extrapolated 100-epoch runtime includes training and validation
loss passes. It excludes final full validation/test clustering, checkpoint I/O,
the pilot itself and scanning. It is a rough estimate from a small sample.
Passing train/validation stress tests cannot guarantee identical memory needs
for previously unseen test events.

For a standalone pilot without the automatic training stage, submit:

```bash
bash scripts/hpc/submit_uncapped100.sh --pilot-only
```

Its default walltime is 30 minutes unless `HGCAL_UNCAPPED_WALLTIME` is already
exported. A later normal submission profiles its own GPU again.

## Effective batch versus microbatch

`--batch-size 8` still means eight events per optimizer update. For example,
microbatch 2 uses four forward/backward passes before one gradient clipping,
AdamW update and scheduler step. InfoNCE is event-local in this benchmark, so
weighting microbatches by event count preserves the effective-batch objective.
The final partial batch is normalized by its actual event count. Zero-loss
events keep their place in the event average. Dropout masks and floating-point
rounding can differ from a dense batch, so this does not promise bitwise equality.

Validation and final inference also use the selected microbatch. The pilot never
reduces the LC count or silently switches precision. Milestone checkpoints are
from the 100-epoch cosine schedule; epoch 60 is not a separate 60-epoch schedule.
Final scores use the minimum-validation-loss checkpoint for each encoder and
validation-selected cutoffs, frozen for test.

## Results and completion

Replace the ID below with the receipt from submission:

```bash
job_id=YOUR_JOB_ID.pbs-8
tail -n 50 "results/$job_id/job.log"
cat "results/$job_id/pilot/summary.json"
find "results/$job_id" -maxdepth 3 -name PASS.json -print
```

Files:

- `results/<PBS ID>/job.log`: pilot selection, runtime estimate and epoch progress.
- `results/<PBS ID>/pilot/microbatch_*.json`: measured attempts, including OOMs.
- `results/<PBS ID>/pilot/summary.json`: chosen batching, memory and timing data.
- `results/<PBS ID>/pilot/PASS.json`: **pilot completion only**.
- `results/<PBS ID>/launch.json`: exact full-run arguments and pilot fingerprint.
- `results/<PBS ID>/full-*/config.json`: actual full-run settings.
- `results/<PBS ID>/full-*/{transformer,edgeconv}/epoch_NNN.pt`: retained milestones.
- `results/<PBS ID>/full-*/evaluation/`: separate validation and test scores.
- `results/<PBS ID>/full-*/PASS.json`: **successful full training and evaluation**.

Absence from `qstat` alone does not establish success. A pilot marker alone does
not establish full-run completion. If walltime expires, inspect `last.pt`; the
current benchmark does not implement a resume-training command.

The first-round sweep notebook does not automatically discover `uncapped100-*`
receipts. Inspect this run directly or explicitly add its PBS ID to an analysis.

## Local checks

```bash
python run.py test -v
bash -n scripts/hpc/submit_uncapped100.sh scripts/hpc/run_uncapped100.pbs
bash scripts/hpc/submit_uncapped100.sh --dry-run
```

CPU checks cover accumulated updates (including partial and zero-positive
batches), uncapped training/evaluation, inference microbatching, milestone
retention, pilot gating and mocked PBS submission. GPU feasibility and actual
runtime are established only by the allocated pilot.
