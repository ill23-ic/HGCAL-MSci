# Complete proposed-run delivery

**27 November update:** use [UNCAPPED_TRANSFORMER_SWEEP.md](UNCAPPED_TRANSFORMER_SWEEP.md) for the requested
uncapped epoch/dimension/depth study. It includes depth 5 and a shared 100-epoch
control. The older generic menus below keep their original capped defaults.

> Paths updated on 27 November 2026. Run commands from the benchmark root
> (the directory containing `run.py`). For deployment, set `CODE` to a new
> structured release directory; see [deployment](DEPLOYMENT.md). Scientific
> evidence and verification limits below retain their recorded dates.

25 November 2026. Start with `RUN_IMPLEMENTATION_AUDIT.md` for what the code does,
fixes, fairness controls and remaining optional work. No jobs were submitted.

## Run menus

All training menus default to Transformer, 3 blocks, 3D embeddings, zero dropout,
FP32, batch 8, AdamW LR3e-4 and 5% warmup. LC-selection and evaluation seeds stay
42 when training seeds change. Every generated training JSON requires the
reference run's exact raw train/validation cohort and fingerprints.

| `--group` | Generated runs | Purpose |
|---|---|---|
| convergence | 2: uncapped cosine150 and plateau150 | Fresh schedule comparison; plateau can stop earlier. |
| factorial | 2 paired-model jobs: cap1028/100, uncapped/60 | Missing historical cells; compatibility caveats apply. |
| factorial-controlled | 4 paired-model jobs: caps1028/0 × epochs60/100 | Complete fresh attribution study under this protocol. |
| dimensions | 6: 2/3/4/8/16/32D, cap1028/100 | Low-cost dimension screen with common epoch budget. |
| depth | 4: 2/3/4/6 blocks, cap1028/100 | Depth screen. |
| depth-lr | 3: six blocks at LR1e-4/3e-4/1e-3 | Check whether deep-model optimization needs a different LR. |
| geometry-simple | 4: none/angular/angular_z/xyz, cap1028/100 | Geometry screen; Z is not layer ID. |
| geometry | 2: control/xyz, cap1028/100 | Smaller legacy-geometry comparison; overlaps geometry-simple. |
| seeds | 3 uncapped/100 Transformer runs at seeds42/43/44 | Baseline stability. |
| loss-pilot | 4 cap1028/100 seed42 runs | SupCon, native unweighted, sphere unweighted, native energy ablation. |
| loss-tuning | 6 cap1028/100 runs | Three SupCon temperatures and three native-loss margin/reg settings. |
| loss-final | 12 uncapped/100 menu entries | Four loss variants × seeds42/43/44. Select retained candidates; not an instruction to run all. |
| optional-cap2048 | 1 cap2048/100 paired-model job | Optional data-completeness point, after profiling. |
| readout | 1 frozen-source validation readout pilot, 128 events | Uses the models actually present in source config; no training. |

Menus overlap by design. Reuse an exactly matching result after checking all
configuration/source/manifest fields; do not submit every menu. Start with
resource profiling and the loss pilot or schedule pair according to the current
scientific priority; promote only selected capped candidates to uncapped runs.
Generic training flags also allow a selected architecture/loss at a new seed.
The default dimension/geometry screen uses 100 epochs rather than the proposal's
suggested 60-epoch initial screen; change that budget consistently before
submission if a shorter screen is preferred.

## Upload and existing environment

From the Mac, run the delivery's helper with your working SSH hostname:

```bash
bash upload_next_experiments.sh ill23@YOUR_WORKING_LOGIN_HOST
```

The helper verifies a small source archive and uploads into a new directory
under `/rds/general/user/ill23/home/HGCAL/experiment_code/`. It prints the exact
directory. It does not download datasets, modify the working benchmark, install
packages, run inference or submit a job. Set CODE below to that printed path.

On HPC:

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
"$benchmark_python" run.py jobs plan --group loss-pilot \
  --source-run "$SOURCE" --data-dir "$DATA" \
  --output-root "$RESULTS/loss-pilot-20261125a" \
  --spec-dir "$RESULTS/loss-pilot-20261125a-specs"
SPEC="$RESULTS/loss-pilot-20261125a-specs/native_unweighted_seed42.json"
bash scripts/hpc/submit_experiment_spec.sh "$SPEC"  # print JSON and PBS command only
```

`load_benchmark_environment check` performs import checks using the existing
interpreter. If it fails, diagnose the reported import/module mismatch first.
Do not run `bash scripts/hpc/setup_cx3.sh` as a repair: its separate setup mode can install
packages. No VS Code or Jupyter server is needed for these terminal scripts.

## Resource pilot and concrete request

Historical L40S observations in the proposal were 17.53 min for Transformer
cap1028/60, 166.19 min for uncapped/100, 195.47 min for EdgeConv uncapped/100,
and 73.21 min for the XYZ-bias Transformer cap1028/60. They are contextual
observations from earlier runs, not fresh measurements here. A simple forecast
for uncapped Transformer/150 is 4.15 h; EdgeConv/100 plus Transformer/100 is
already about 6.0 h before additional workflow costs. New losses/geometry may
differ substantially. Thirty-two GB below is host memory, not GPU VRAM.

Proposed bounded pilot allocation: 1 GPU, 4 CPUs, 32 GB host memory, 20 minutes.
Only run the following after authorizing that allocation:

```bash
qsub -I -l select=1:ncpus=4:mem=32gb:ngpus=1 -l walltime=00:20:00
```

Inside the allocated session, return to CODE, load the existing environment as
above, restore SPEC, then run:

```bash
"$benchmark_python" run.py profile --spec "$SPEC" \
  --output "$RESULTS/resource-pilot-native-20261125a" --microbatches 1 2 4 8
```

This executes one real training update per candidate on the largest raw
training events. `PROFILE.json` reports fit/OOM, selected LC counts, timings and
GPU allocated/reserved peaks. It does not save scientific checkpoints or change
the job JSON. Select a fitting microbatch with headroom and predeclare it in the
relevant JSONs using `--microbatch-size`. Microbatching preserves event-mean loss
weighting, but numerical/tied-kNN behavior can depend on batch shape; compare
models under a consistent, recorded policy. One-update fit does not guarantee
whole-run fit or an accurate full-runtime estimate.

The prepared full-job PBS command requests **1 GPU / 4 CPUs / 32 GB host memory /
8 hours**. This is a resource proposal, not measured need. After reviewing a
single JSON and authorizing its compute, submit only that job:

```bash
bash scripts/hpc/submit_experiment_spec.sh "$SPEC" --submit
```

A `.submitted/receipt.tsv` reservation prevents accidental duplicate submission
of the same spec. Failed submission retains the reservation for inspection.
Queue/server reachability has not been checked here. Record job/run evidence in
the project's run registry; there is no automatic registry reconciliation yet.

## Frozen readout and common LC population

After a run completes, generate group `readout` using THAT completed run as
`--source-run`. The 128-event pilot can be expanded to the full validation
population after feasibility checks. Direct equivalent for one trained model:

```bash
"$benchmark_python" run.py experiments readout \
  --source-run "$COMPLETED_RUN" --data-dir "$DATA" \
  --output "$RESULTS/native-readout-20261125a" --models transformer \
  --events 128 --evaluation-cap 0
```

Run inference inside an authorized GPU allocation. Omit `--evaluation-cap` for
the training population; use the same explicit cap for fixed-population
comparisons across models/caps. Per model this evaluates cosine average linkage,
raw Euclidean average linkage, unit-embedding CLUE and raw-embedding CLUE, plus a
shared physical XYZ CLUE baseline. Settings record source checkpoint hashes,
sample IDs, retained LC indices, grids and inference batch size. Cutoffs/CLUE
parameters are fitted only on the calibration half; the other half reports.
Both halves remain development validation because checkpoint selection used
all validation loss. No test payload is opened.

Default CLUE grids use four distance radii × three density thresholds × one
outlier factor. Unit-weight and energy-weight density thresholds have different
units; predeclare a suitable energy grid when using `--weights energy`. Raw
embedding scale can differ between losses: report the sweep and boundary
winners rather than treating a fixed raw radius as a universal physical scale.
Cosine and native Euclidean AUC are explicitly distinguished.

## Resume and older continuation

Use all original training flags and add:

```bash
--resume-from /ABSOLUTE/INTERRUPTED_RUN/transformer/last.pt \
--output /ABSOLUTE/NEW_RESUMED_RUN
```

Resume requires a **completed-epoch** checkpoint plus sibling `best.pt` and
`loss_curve.csv`, with the source run's `config.json` one level above. Horizon,
model, objective, manifest, schedule, source hashes and runtime versions must
match. This is not a way to extend a 100-epoch cosine schedule to 150 epochs.
Within-epoch checkpoints are rejected; preserve/use an earlier completed
milestone only when its sibling best was selected no later than that milestone.
Original files are untouched. CPU tests demonstrate exact weight agreement for
an interrupted/resumed run; no cross-runtime/CUDA identity claim is made.

For the independent epoch-60 replay/held-LR experiment, follow
`TRANSFORMER_STUDY.md` and its pinned source/checkpoint checks. It remains
separate from fresh cosine/plateau runs and does not substitute `best.pt` for
the epoch-60 checkpoint. Optional unimplemented proposal items and diagnostic
limits are listed explicitly in `RUN_IMPLEMENTATION_AUDIT.md`.
