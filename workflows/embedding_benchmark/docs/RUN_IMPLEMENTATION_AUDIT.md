# HGCAL proposed-run code audit

**27 November update:** [UNCAPPED_TRANSFORMER_SWEEP.md](UNCAPPED_TRANSFORMER_SWEEP.md) supersedes the diagnostic
and requested-sweep coverage limits below: extension-aware stratified milestone
diagnostics, all-validation best embeddings, per-epoch GPU peaks and bounded
uncapped job lanes are now implemented. Older generic menus remain unchanged.

> Paths updated on 27 November 2026. Run commands from the benchmark root
> (the directory containing `run.py`). For deployment, set `CODE` to a new
> structured release directory; see [deployment](DEPLOYMENT.md). Scientific
> evidence and verification limits below retain their recorded dates.

25 November 2026. Scope: the working `attention_edgeconv_benchmark` experiment
pipeline and the 24 November next-experiments proposal. This is a source and CPU
fixture audit. No detector-data training, GPU allocation, remote verification or
job submission was performed. Improvements described below are implemented
capabilities, not measured improvements in reconstruction.

## What the code does

The task is **supervised embedding learning**. A layer cluster (LC) enters as
four features: `(x/300, y/300, z/300, log1p(E))`. An event is a variable-length
sequence of LCs. Each LC receives a learned coordinate vector. A separate
clustering algorithm turns those vectors into reconstructed shower labels.
`gen_idx` supplies training truth; using those labels to define positive pairs
does not make this implementation self-supervised.

| File | Actual role |
|---|---|
| `data.py` | Seed-42 file split within each sample directory; deterministic event-specific uniform LC selection without replacement; cap 0 means all LCs. Saves raw record SHA-256, run/lumi/event, retained indices and original LC count. Pads sequences; unknown labels -1, padding -2. |
| `models.py` | Shared 4→128→128 stem, pre-norm residual blocks and output head. Transformer uses global 8-head attention; EdgeConv recomputes k=24 neighbours in hidden space and max-pools edge messages. Default study architecture: 3 blocks, FFN width 256, 3 output dimensions, dropout 0. It is not the older 4-layer/5-class classifier. |
| `train.py` | AdamW, LR 3e-4, weight decay .01 on matrix parameters, no decay on scalar/vector parameters; 5% linear update warmup then cosine, global gradient clipping at 1. Event-mean loss and correctly weighted microbatch accumulation. Saves atomic best/last/milestone checkpoints. |
| `metrics.py`, `evaluate.py` | Cosine average-linkage clustering, threshold search by mean event ARI, sampled labelled-pair cosine AUC, partition and energy-overlap matching metrics. One-to-one matching uses 70% truth and 50% reconstructed labelled-energy overlap. Macro ARI and pooled matching ratios answer different questions. |
| `benchmark.py`, `uncapped100.py` | Historical paired benchmark and uncapped profiling/training workflow. Retained for compatibility; not the new extension entry point. |
| `transformer_study.py` | Pinned epoch-60 continuation experiment: replay control, held-LR/cooldown branches, optional extension. Needs the actual epoch-60 checkpoint and a successful replay gate. It does not implement fresh plateau training. |
| `advanced_experiments.py` | Adds validation-controlled warmup/plateau scheduling, geometry attention biases, extension-aware checkpoint loading and sampled per-block/global gradient logging. |
| `embedding_objectives.py` | New loss adapter: exact archived SupCon, native Euclidean discriminative loss, normalized sphere variant, separate energy weighting; safe completed-epoch resume. |
| `next_experiments.py` | Train/validation-only CLI, source/config/manifest records, frozen raw-cohort verification, threshold calibration/reporting halves, common evaluation-population override and frozen-checkpoint readout studies. |
| `clue_readout.py` | CPU CLUE prototype with cKDTree queries, a flat inclusive-radius density kernel, deterministic density ties, seeds/outliers and follower propagation. Supports physical XYZ, unit embeddings and raw embeddings. |
| `experiment_job_specs.py` | Writes explicit JSON command arguments for run menus. Executes one JSON inside an existing allocation. Planning never submits a sweep. |
| `profile_training_resources.py` | New bounded resource pilot: the largest frozen training events, one real forward/backward/optimizer update per model and candidate microbatch. Records GPU peak memory and elapsed time; does not promote pilot weights. |
| `scripts/hpc/run_experiment_spec.pbs`, `scripts/hpc/submit_experiment_spec.sh` | One-job PBS wrapper and dry-run-first submit helper with duplicate reservation and receipt. Reuses the existing HPC interpreter. |
| `build_source_release.py` | Source-only, hash-verified release builder and upload helper. Creates a new remote release directory and refuses replacement. |

## Losses and the fairness controls

**SupCon/InfoNCE:** normalize each LC vector; compare dot products divided by
temperature .1. For each labelled anchor with at least one other same-truth LC,
average its negative log probability over same-truth positives. Average over
valid anchors, then over events. Unknown/padded LCs do not enter this objective.
An event with no positive anchors contributes zero. This new adapter delegates
to the original function exactly; an equality test checks that contract.

**Native discriminative loss:** cluster means are computed in raw Euclidean
embedding space. For each truth group, square the positive part of
`distance(LC, centre) - delta_v` and average. For each unequal pair of group
centres, square the positive part of `2*delta_d - centre_distance` and average.
Add `reg_weight * mean(norm(centre))`. Average groups within events and events
within a batch. Defaults are delta_v=.5, delta_d=1.5, reg_weight=.001.
Singleton groups remain eligible; a single-group event has zero repulsion term.
This is a conventional discriminative objective implemented for this loader,
not a claim of exact reproduction of another repository's complete training.

**Sphere variant:** normalize LC vectors before computing that margin loss.
Its pilot defaults are delta_v=.1, delta_d=.4, reg_weight=0. The code rejects
delta_d>=1: the target centre separation is 2*delta_d and cannot exceed the
unit-sphere diameter. This bound alone does not guarantee simultaneous packing
of every shower centre. Sphere and native variants change geometry and must
have separate labels in comparisons.

**Energy weighting:** a separate native-loss ablation. Energy weights both the
centre and within-group pull; groups/events still receive equal outer weights.
Zero-energy groups are omitted. It is not mixed into the primary SupCon versus
unweighted-discriminative comparison. No energy-weighted SupCon is claimed.

Use the same raw cohort, input features, architecture, cap, zero dropout,
initialization/order seed, LC-selection seed, effective batch and budget for the
primary loss comparison. Different objectives use different valid-anchor/group
rules; those differences are part of the experiment. Loss magnitudes are not
comparable across objectives. Select each checkpoint by its own declared
validation objective, then compare reconstruction under a declared readout
protocol. The tuning menu gives three configurations each to SupCon and native
discriminative loss; do not give one objective an unrecorded larger search.

## Findings, fixes and remaining limits

| Finding | Action / interpretation |
|---|---|
| Dimension/depth menus covered only part of the proposal. | Completed dimensions 2/3/4/8/16/32 and depths 2/3/4/6, plus six-layer LR checks. |
| No matched discriminative-loss comparison existed. | Implemented the objectives, eligibility rules, component logs and pilot/tuning/seed menus above. |
| Losses normalize differently, but only cosine readout existed. | Added raw Euclidean average linkage and raw-embedding CLUE alongside cosine/unit-vector readouts. The Euclidean and cosine threshold grids each have 17 candidates by default. |
| The readout helper forced inference batch size 1. | Default now follows the source evaluation microbatch or batch size; explicit override is recorded. The historical EdgeConv batch-versus-single discrepancy remains unresolved. No causal explanation or batch-invariance claim is made. |
| Readout AUC sampling hard-coded seed 42. | Now uses the source evaluation seed. Native Euclidean AUC uses negative raw distances on the same pair identities; cosine AUC retains its explicit cosine name. |
| Resume support was absent. | Added completed-epoch resumption into a NEW output directory, restoring optimizer/scheduler/best state and curves. Rejects changed horizon, objective, architecture, manifest, source hashes or runtime versions, partial epochs and future-selected best checkpoints. |
| The fresh plateau comparison and old continuation experiment are different. | Preserved both, with separate commands and scientific questions. Never replace epoch_060.pt with best.pt. |
| True layer IDs are not loaded. | `angular_z` is explicitly a delta-Z proxy, not a layer-distance implementation. No detector-layer IDs are invented. |
| The physical CLUE baseline is full-event XYZ. | Treat as exploratory; not official layerwise CLUE, CMS TICL CLUE3D or a production-performance reference. |
| Checkpoint selection uses all validation loss. | Calibration/reporting halves separate readout threshold fitting, but the reporting half remains development validation. It is not an untouched final test. Test payloads are never opened by the new training/readout paths. |
| Historical cap/epoch runs differ from the new protocol. | Added a complete fresh 2×2 cap/epoch menu if strict attribution is needed. Merely filling two historical cells does not eliminate initialization or runtime differences. |
| Evaluation cap changes the population as well as the model recipe. | Common evaluation-cap override reloads the same hashed raw events and records selected indices. Report fixed-population and complete-recipe comparisons separately. |
| Geometry/attention/CLUE costs can grow rapidly with event size. | Added an exact-architecture training-update resource pilot. CLUE is a CPU prototype; dense attention and average linkage remain quadratic. No GPU runtime or memory guarantee. |
| Old diagnostic scripts assume historical checkpoint schemas and sampling. | Retained for the original frozen runs. They are not silently advertised as extension-aware, multiplicity-stratified diagnostics. |

The six historical core files remain unchanged and match the pinned study
hashes. Existing uncommitted changes elsewhere in `HGCAL-MSci` were preserved.
The reported remote-only phase-2 source ZIP was not found locally in this
session; this release audits and freezes the populated local working code, not
an independently reconciled new remote export. Remote checkpoint presence,
queue state, dataset health and imports still require HPC checks.

## Coverage of the proposal

Implemented run preparation covers the priority cap/epoch cells, fresh full
factorial option, longer cosine versus plateau, depth and dimension screens,
geometry screens available with current inputs, seed repeats, loss pilots and
matched loss tuning, optional cap2048, raw/cosine/CLUE readouts, continuation
study and completed-epoch resume. See `COMPLETE_RUNS.md` for exact menus.

The optional local/global hybrid, larger EdgeConv k experiment, true detector
layer bias, new plotting notebook, full per-epoch attention/similarity analysis,
stratified uncapped embedding export and whole-pipeline latency study are not
implemented by this release. Those are distinct follow-up analyses/designs, not
prerequisites for the listed training jobs. Gradient diagnostics are sampled on
update 1 and every 100 updates; ARI/AUC are evaluated after checkpoint selection,
not every epoch. There is no automatic final-test unblinding or job sweep.

## Validation

Local CPU verification uses the existing astroenv interpreter, with no installs.
The complete suite has 55 tests, including analytic loss/gradient cases,
unknown/padding and singleton handling, sphere guards, real fixture training
and raw readout, test-payload isolation, exact CPU weight equality after
interruption/resume for cosine and plateau, changed-horizon rejection, bounded
resource-pilot execution for both encoders, geometry behavior, provenance,
microbatch accumulation and submission dry-run/duplicate guards.

The frozen delivery also contains the packaged test output, source/archive
checksums and `VALIDATION.md`. These verify the small fixtures and software
contracts. They do not establish detector-data accuracy, statistical
significance, CUDA numerical identity, resource fit or scheduler availability.
