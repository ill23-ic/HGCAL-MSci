# Uncapped SupCon study — audit and launch guide, 27 November 2026

**Recommendation:** start with `core` (three independent 60/100/150-epoch
Transformer controls). If a longer overnight campaign is acceptable, choose
`recommended` (those controls plus 4D, 8D, two blocks and four blocks). `all`
prepares/submits all 12 distinct requested runs. Every new run uses **dropout 0**,
as explicitly confirmed by the user. The earlier dropout-0 run is preserved;
the new 100-epoch control replaces its role as the main diagnostic reference.

This is a fresh local source/metadata audit and CPU verification. There is no
live HPC evidence in this delivery. “No completion evidence” does not establish
that a run has never been executed elsewhere. Inspect current queue/results
before submitting duplicates. No upload or submission was performed here.

## What the existing newer code can do

| Priority | Prepared capability | Audit finding / decision for tonight |
|---|---|---|
| 1 | `next_experiments.py`: fresh Transformer training | Reuses exact archived SupCon reduction, width 128, 8 heads, AdamW, batch 8 and FP32. Generic dimension/depth recipes are capped at 1028; old depth menu omits 5. Use the new `tonight` planner for this request. |
| 1 | New `run_diagnostics.py` + evaluation cache | Fixed full-LC validation-event snapshots at epochs 20/60/100/150 when reached, final epoch and best checkpoint; all-validation embeddings cached at best. This supplies the requested new latent reference and comparable records for every candidate. |
| 2 | Frozen `experiments readout` | Already supports cosine/Euclidean average linkage and unit/raw-embedding CLUE, plus exploratory physical XYZ CLUE. Valuable after control checkpoints exist; begin with a bounded pilot, then evaluate common validation populations. No retraining required. |
| 2 | Independent seeds 43/44 | Existing generator supports fixed LC/pair seeds and changed training seeds. Stronger evidence than another large architecture sweep once a promising candidate is selected. Historical capped seed tests do not establish uncapped stability. Not added to tonight's requested 12. |
| 3 | Fresh cosine150 vs warmup/plateau150 | Implemented in the `convergence` menu. A useful optimization follow-up; choose it after the required epoch controls rather than changing two axes within the primary comparison. Plateau can stop before 150 and would not fulfil a fixed 150-epoch request. |
| 3 | `transformer_study.py` replay/held-LR continuation | Locally tested, but requires the exact archived epoch-60 checkpoint, compatible runtime/source and a replay PASS. Remote source divergence and checkpoint availability are unresolved. Fresh jobs avoid those dependencies. |
| 4 | Native/sphere discriminative losses; energy weighting | Implemented/tested in `embedding_objectives.py`, including margins, eligibility and component logs. Useful CLUE-oriented follow-up, but changes the objective. Keep separate from this SupCon architecture study. |
| 5 | Angular/angular-Z/XYZ geometry, six-block LR screen, cap factorial | Implemented. Geometry can add quadratic memory; true layer IDs are absent. Full factorial answers cap attribution, not the requested architecture question. Defer until this study has a clear result. |
| Deferred | `workflows/learned_coordinates_clue/` hard-CLUE margin learner | Earlier report contains a two-epoch/eight-event CPU smoke, with all-merged latent readout. It has been run in that limited sense; it is not evidence of a useful full run. Distinct framework/dependencies, unnecessary for tonight. |
| Deferred | `workflows/raw_clue_baseline/` original raw-coordinate CaloEmbed adapter | Earlier synthetic tests executed; no reproduced real-data baseline in its report. Requires actual compatible HDF5/fractional truth and native dependencies; current CLUEEEE hard labels cannot establish that physics comparison. |
| Deferred | Separate `CaloEmbed-CLUEEEE/` integration | Different model/features/margin loss/native CLUE runtime. Last HPC environment snapshot lacks its interpreter. Do not resume its setup or analysis environment for this task. |

Sources inspected: current benchmark runtime, models/losses/train/evaluation,
profiling/planning/PBS/packaging/tests; baseline and pilot reports/entry guides;
separate adapter README; project status, 25 November HPC environment/queue audit,
and the 42-row historical run registry/manifest. The latter indexes 21 paired
configurations, including capped 8D/16D and four-/six-block runs. It records only
one uncapped/100/3D/three-block/dropout-0 configuration (`3048859.pbs-8`,
`full-20261121T235345Z-840060f5`). No local completion evidence was identified for
the new uncapped sweep under tonight's exact protocol. Other frameworks were
triaged from their sources/reports; their native dependency suites were not rerun.

## Ranked requested runs and allocation

All rows: Transformer only, uncapped train/validation, zero dropout, SupCon
temperature .1, no geometry bias, width 128, 8 attention heads, LR 3e-4,
weight decay .01 on matrix parameters, clipping 1, 5% warmup/cosine,
training/selection/evaluation seed 42, effective batch 8, microbatch 8 by default.
Each job requests **one L40S GPU, four CPUs and 32 GB host RAM**.

| Rank | Run name | Epochs | Embedding D | Blocks | Training forecast | Requested walltime | Reason |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | u100_d3_b3 | 100 | 3 | 3 | 2.77 h | 6 h | Shared reference and richer latent evidence |
| 2 | u60_d3_b3 | 60 | 3 | 3 | 1.66 h | 4 h | Lower-budget recipe and efficiency |
| 3 | u150_d3_b3 | 150 | 3 | 3 | 4.15 h | 8 h | Benefit of a longer fresh cosine schedule |
| 4 | u100_d4_b3 | 100 | 4 | 3 | 2.77 h | 6 h | Small capacity increase |
| 5 | u100_d8_b3 | 100 | 8 | 3 | 2.77 h | 6 h | Moderate capacity increase |
| 6 | u100_d3_b2 | 100 | 3 | 2 | 1.85 h | 5 h | Shallower speed/quality tradeoff |
| 7 | u100_d3_b4 | 100 | 3 | 4 | 3.69 h | 8 h | First depth increase |
| 8 | u100_d2_b3 | 100 | 2 | 3 | 2.77 h | 6 h | Strong bottleneck; normalized 2D lies on a circle |
| 9 | u100_d16_b3 | 100 | 16 | 3 | 2.77 h | 6 h | Follow smaller-dimensional results |
| 10 | u100_d3_b5 | 100 | 3 | 5 | 4.62 h | 10 h | New depth endpoint; optimization/cost risk |
| 11 | u100_d32_b3 | 100 | 32 | 3 | 2.77 h | 6 h | Upper dimension endpoint |
| 12 | u100_d3_b6 | 100 | 3 | 6 | 5.54 h | 12 h | Highest depth cost and memory risk |

These are **rough training forecasts, not fresh measurements**: 166.19 minutes
for an earlier uncapped/100 Transformer is recorded in the prior complete-run
guide. Forecast = that time × epochs/100 × blocks/3. Dimension cost is assumed
roughly unchanged because it changes the output head, while attention width and
SupCon's pair matrix remain fixed. Linear block scaling is only a budgeting
heuristic; the loss cost, padding, GPU kernels and I/O do not scale that way.
Final evaluation/linkage, compression, snapshots and queue waits are additional.
If using smaller microbatches, these estimates can become substantially wrong.
Measure actual epoch timings before drawing throughput conclusions.

| Selection | Runs | Approximate GPU-hours of training | Suggested concurrency |
|---|---:|---:|---|
| core | 3 | 8.6 | 2 single-GPU lanes; approximately 6 h longest training lane |
| recommended | 7 | 19.7 | 2 lanes; approximately 11.4 h of training on the longer lane |
| all | 12 | 38.1 | 2 lanes; approximately 21.5 h on the longer lane |

Four lanes may reduce elapsed compute time if the account/queue permits, but
there is no promise of simultaneous scheduling. The full study is unlikely to
finish in a short night on two GPUs. More GPUs inside one job do not accelerate
this single-GPU trainer. The launcher balances estimated work between lanes;
each lane's next job waits for its predecessor, including predecessor failure.
Other jobs already on the account are outside this invocation's lane limit.

The resource syntax and L40S 48 GB VRAM are checked against the current
[Imperial RCS GPU guide](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/queues/gpu-jobs/).
Host RAM and GPU VRAM are separate. Walltime requests include generous headroom
but are not guarantees; current queue/account limits must permit them.

## Scientific interpretation

- The dimension-3/three-block/100-epoch control appears in all three questions
  and runs only once. This produces 12 unique jobs, not 13.
- The 60/100/150 jobs start independently, each with its own complete cosine
  horizon. They compare training recipes/budgets, not a single trajectory stopped
  at different points. Epoch 60 of cosine150 is not equivalent to cosine60.
- Dimension and depth vary one axis at a time against the same fresh control.
  SupCon uses normalized vectors: high-dimensional raw scale is not itself a
  performance improvement. Geometry/collapse summaries help explain the result.
- Every run checks the exact reference manifest hash, then training verifies
  raw train/validation record identities, order, hashes and file splits against
  it. No train/validation event limit is present. The reference run is read only.
- Single-seed rankings are screening evidence. Repeat selected candidates at
  seeds 43/44 before claiming a robust improvement; retain seed42 as a result.
- All validation loss selects best.pt. A fixed half calibrates the readout and
  the other half reports; both remain development validation. Use that same
  protocol for the new control and candidates. Do not compare directly with the
  old full-validation aggregate as if populations/protocols were identical.
- Full-event means all LCs in this supplied dataset; hard gen_idx truth is not
  fractional CaloParticle truth. No official production-CLUE physics claim follows.

## Extra analysis data now collected

1. **All-validation best embeddings**, reusing final evaluation's inference:
   `transformer/validation_embeddings/event_*.npz` stores raw float32 vectors,
   features, original retained LC indices, generator labels, energies and event
   IDs. `CACHE.json` pins checkpoint/config/manifest hashes, every file hash,
   calibration/reporting identities and frozen cutoff. Unit vectors are derived
   from raw vectors; all output dimensions are retained without PCA/UMAP.
   These caches allow new readouts and plots without GPU re-inference.
2. **Fixed 24-event milestone snapshots** at epochs 20/60/100/150 when reached,
   final epoch and selected best checkpoint. Selection is deterministic across
   runs using truth multiplicity × LC-count rank tercile, with all LCs retained.
   These are diagnostic examples, not an unbiased population estimate. They
   retain raw/unit vectors and the same sampled positive/negative pair indices.
3. **Collapse/separation evidence** on those events: raw norm range/mean, unit
   covariance trace/effective rank, positive/negative cosine quantiles and AUC,
   eligible SupCon-anchor counts; truth-cluster radii, separation, singleton and
   coincident-centre flags under uniform and energy weights. Unit-space centres
   are arithmetic means, not renormalized. Undefined geometry remains undefined.
4. **Fragmentation/merges at best** for the fixed sample using the already frozen
   calibration cutoff, plus reconstructed labels. All-validation per-event
   ARI/matching/energy/count metrics and multiplicity summaries remain in
   `evaluation/`; use these for population comparisons and later paired event
   uncertainty, not only a global score.
5. **Resources and optimization:** existing epoch loss/LR/order hashes/timings,
   sampled per-block/global gradient norms and clipping flags, plus new per-epoch
   GPU allocated/reserved memory peaks and separately recorded diagnostic time.
   Last/best and every-20-epoch checkpoints remain. Final150 is in last.pt.
6. **Operations:** immutable job JSONs/hashes, PBS submission receipts and
   start/end/exit records per executed spec. A killed launcher may leave a
   running record; reconcile it against PBS, log and PASS rather than assuming
   success. These sidecars do not automatically update the workspace registry.

The full best cache is linear in LC count and dimension; for example 1.95 million
LCs × 32 × four bytes is about 250 MB for raw vectors before compression, plus
features/truth/indices/metadata. Actual counts/bytes depend on the run. Twelve
runs and optimizer milestone checkpoints add storage; keep them on existing
HPC results storage and download only the required analysis artifacts.

Not enabled tonight: dense attention matrices or full N×N similarity dumps,
per-epoch full-validation linkage/CLUE sweeps, silhouette scores, new test
unblinding, guessed detector layer IDs, or new environments. These add cost or
need information not in the loader. A small attention probe and true layer
metadata would be separate follow-ups if an architecture result warrants them.

## Upload and prepare

Use the release's `upload_next_experiments.sh` from the Mac with your usual
working SSH destination. It verifies a small source archive and creates a NEW
remote release directory; it does not overwrite the divergent working source,
copy data/environments or submit. Set CODE to the path it prints.

On HPC, with CODE set to that new directory:

```bash
cd "$CODE"
export HGCAL_PYTHON="$HOME/HGCAL/HGCAL-MSci/local/venv/bin/python"
STUDY="$HOME/HGCAL/attention_edgeconv_benchmark/results/tonight-$(date -u +%Y%m%dT%H%M%SZ)"
bash scripts/hpc/prepare_uncapped_sweep.sh "$STUDY" 8
PLAN="$STUDY/PLAN.json"
/opt/pbs/bin/qstat -u "$USER"
```

`prepare_uncapped_sweep.sh` only checks imports/checksums and writes metadata plans.
It uses the documented existing PyTorch module/venv in check mode. It never
installs packages. Diagnose reported missing imports/module errors before
submission. Inspect RUNS.csv/specs and current qstat to avoid duplicates. The
archived SOURCE must still be available; a hash mismatch must be investigated,
not bypassed. HGCAL_REFERENCE_RUN and HGCAL_DATA_DIR can relocate identical
reference/data trees; the reference checksum remains required.

## Preview, then choose one submission

```bash
# Preview only; three independent runs:
"$HGCAL_PYTHON" run.py uncapped-sweep submit --plan "$PLAN" --preset core

# CHOOSE ONE of these three commands, not all three:
"$HGCAL_PYTHON" run.py uncapped-sweep submit --plan "$PLAN" --preset core --lanes 2 --submit
# "$HGCAL_PYTHON" run.py uncapped-sweep submit --plan "$PLAN" --preset recommended --lanes 2 --submit
# "$HGCAL_PYTHON" run.py uncapped-sweep submit --plan "$PLAN" --preset all --lanes 2 --submit
```

Or choose a particular selection with `--names u100_d3_b3 u100_d4_b3 ...` instead
of `--preset`. Duplicate/already-started runs are rejected before submission.
Later additions can use `--names` containing only unsubmitted runs. Each call
has its own lane limit and pilot; avoid overlapping submissions if a global
two-GPU ceiling is desired.

Submission first queues a **30-minute, one-L40S/4-CPU/32-GB pilot** on the largest
frozen training events for six blocks and 32D, using the exact common microbatch.
It makes one real update per endpoint, checks for OOM and at least 10% reserved
VRAM headroom. Training jobs have afterok dependencies on the pilot, then
afterany dependencies along each lane. The pilot does not save trained weights.
Success is not proof of whole-run fit or an accurate runtime forecast.

If microbatch 8 fails, training dependants must not be treated as runnable:
inspect pilot logs and qstat, remove its unstarted dependent jobs by their exact
recorded IDs, and prepare a NEW output root with microbatch 4 (then 2/1 if needed)
for **all comparisons**, including the control. No automatic retry or silent
microbatch changes occur. Dependency failures can leave held jobs in PBS.
Record/resolve them before launching another campaign. Do not delete historical
outputs or clear reservations blindly; a failed submission may have partially
submitted other jobs. Use `submission-*/` records and qstat to reconcile.

Run each training job on its own GPU. Do not manually execute GPU training or
inference on the login node. Splitting a sweep into independent jobs lowers each
job's walltime and isolates failures. Do not split an individual fresh schedule
into separately configured 60/100/150 jobs or use old best.pt as a continuation.
Same-horizon resume still requires a completed-epoch checkpoint and compatible
siblings/source/runtime. A walltime kill within an epoch can overwrite last.pt
with a partial state; safe earlier checkpoint recovery may require its matching
best state and is not guaranteed by this launcher.

## Verification and limits

Run `python run.py test -v` in the existing local environment. The added tests
exercise exact sweep coverage/deduplication, changed-spec/reference rejection,
real five-block/8D uncapped fixture training, all-validation caches, truth
geometry/fragmentation, deterministic sampling, poisoned-test isolation, exact
CPU weight equality with diagnostics enabled/disabled, and mocked two-lane
resource/dependency/duplicate behavior. The full suite also covers objectives,
microbatch weighting, geometry, readout, provenance, continuation and resume.
Release validation records final test results and pinned-source checksums.

No native-dependency suite, actual detector-data analysis/training, CUDA kernel
fit, live queue/runtime, remote source reconciliation or checkpoint availability
was verified here. All scientific results remain pending. The six historically
pinned core files are unchanged. Historical configurations/releases/results are
preserved; the new release uses a fresh code directory and fresh output paths.
