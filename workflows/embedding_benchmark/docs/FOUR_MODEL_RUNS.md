# Four-family comparison additions — 27 November 2026

## Plan and fixed reference

Two executable entry points add raw non-ML CLUE and Max GeoTransformer + CLUE.
The reference is historical job 3048859.pbs-8, run full-20261121T235345Z-840060f5,
manifest SHA256 bfa7a8e3554d45ef24fe7f7b5570c5e9a462aa89b2d7098e06f2755933a0b29b.
Its saved manifest contains 8,000 train / 1,200 validation / 800 test events.
All LC indices and raw-record hashes must match. No new random subset is used.
Only train/validation payloads are opened. Raw CLUE opens validation only.

| Setting | Matched Max | Recipe-style Max | Pure CLUE |
|---|---|---|---|
| Train/validation cohort | Exact historical manifest | Same | Same validation |
| Epochs | 100 | 100 (common budget; upstream YAML says 50) | No training |
| Blocks / width / heads / output | 3 / 128 / 8 / 3 | 6 / 128 / 8 / 3 | Physical XYZ cm |
| Inputs | Same x/300,y/300,z/300,log1p(E) | Upstream seven features; position-derived eta/phi | Exact raw XYZ; original LC energy |
| Loss | Exact archived SupCon, T=0.1 | Upstream energy-weighted margin; purity floor=1 | None |
| Dropout / stochastic depth | Both 0 | Upstream DropPath 0.1 | None |
| AdamW LR / decay / betas | 3e-4 / .01 / (.9,.999) | 3e-4 / .05 / (.9,.95) | None |
| Batch / microbatch / precision | 8 / 8 / FP32 | 8 / 8 / FP32 | Native CLUE float32 |
| Schedule / seed / clipping | Archived warmup .05 + cosine / 42 / 1 | Same schedule/budget/seed/clipping | Deterministic CPU serial |
| Checkpoint | Best full-validation loss | Best full-validation margin loss | None |
| CLUE representation | Unit-normalised (SupCon angular objective) | Raw Euclidean output | XYZ, weighted Chebyshev |

The matched variant changes architecture while retaining inputs, training and
loss. Architecture changes include geometry bias, RMSNorm/QK norm and SwiGLU;
parameter counts need not match. It also exports the SAME cosine average-linkage
threshold sweep/scorer as the historical encoders, to isolate architecture.
The primary requested Max+CLUE result changes the readout too. Common-CLUE
controls for saved Transformer/EdgeConv weights separate this effect.

The recipe-style variant is a supplementary system comparison under the Max
family, not a fifth model family or a claim that only architecture changed.
It retains the common 100-epoch/batch8/FP32 budget rather than upstream's
50-epoch/effective-batch32/bf16 setup. GEN labels are not fractional CP truth;
no purity fractions are invented. Unknown truth enters attention/CLUE but not
supervised loss. Training positive-batch eligibility remains the benchmark's.
Upstream feature geometry is derived from benchmark float32 XYZ (minor rounding
from its x/300 storage); exported physical XYZ is reread exactly from raw records.

## Runtime and compatibility

Use the existing hgcal venv. Production commands reject torch/NumPy/SciPy
versions differing from the archived control (torch2.1.2, numpy1.25.1,
scipy1.11.1); they also verify the six historical core hashes. Do not disable
these checks or upgrade the reference runtime to get a job started.

Native CLUEstering 2.14.0 with cpu serial is required. Preflight runs before
training/data scans and rejects a missing/wrong package. The local astroenv
lacks CLUEstering; local native execution is NOT verified. Check imports in the
actual allocated environment before full jobs; do not assume the old container
or local copied dependency trees are usable. No environment was installed here.

Supply an unmodified external CaloEmbed checkout at
`e4eeb293a71e35a403884183c32b0d2e194581d4`. It is not bundled/copied. Adapter
loads only upstream GeoTransformer and margin loss under a unique namespace,
avoiding unrelated EdgeConv/torch_cluster imports. The sole source substitution
replaces the PyG to_dense_batch import with a tested torch-only batching helper;
learned model operations/weights remain the upstream source. For torch2.1,
a tested FP32 RMSNorm equivalent supplies the missing nn.RMSNorm constructor.
Original upstream files are never edited. Hashes and adaptations are recorded.

## Commands inside allocations

Run from the benchmark checkout or extracted source-only release. Set these to
VERIFIED existing remote paths; local and HPC layouts differ:

```bash
source "$HOME/HGCAL/HGCAL-MSci/local/venv/bin/activate"
REF="$HOME/HGCAL/attention_edgeconv_benchmark/results/3048859.pbs-8/full-20261121T235345Z-840060f5"
DATA="$HOME/HGCAL/CLUEEEE/closeby_layer_clusters"
CALO="$HOME/HGCAL/CaloEmbed"  # verify pinned checkout; may live elsewhere
OUT="$HOME/HGCAL/comparison_v3_20261127" # NEW outputs, never reference results
```

In a bounded GPU allocation, profile EACH variant first:

```bash
python run.py max-geo-clue --source-run "$REF" --data-dir "$DATA" \
  --caloembed "$CALO" --variant matched --device cuda --pilot-only --output "$OUT/pilot-matched"
python run.py max-geo-clue --source-run "$REF" --data-dir "$DATA" \
  --caloembed "$CALO" --variant recipe --device cuda --pilot-only --output "$OUT/pilot-recipe"
```

Each performs one update on the eight largest training events. Inspect PILOT.json,
finite loss and peak CUDA bytes. This is a memory/step check, not a timing forecast
or successful scientific run. A failed pilot/full run must be investigated; no
automatic retries, batch changes, truncation or GPU allocation occurs.

The TWO scientific entry points (three invocations for both Max variants) are:

```bash
python run.py pure-clue --source-run "$REF" --data-dir "$DATA" \
  --device cuda --common-controls --output "$OUT/pure-and-controls"
python run.py max-geo-clue --source-run "$REF" --data-dir "$DATA" \
  --caloembed "$CALO" --variant matched --device cuda --output "$OUT/max-matched"
python run.py max-geo-clue --source-run "$REF" --data-dir "$DATA" \
  --caloembed "$CALO" --variant recipe --device cuda --output "$OUT/max-recipe"
```

Pure CLUE itself uses CPU serial. `--device cuda` above accelerates only archived
Transformer/EdgeConv inference for common controls; omit --common-controls and use
--device cpu for a CPU-only raw baseline. Controls require the ORIGINAL best.pt
for both encoders, matching the reference config/manifest, not a capped cache.
No script submits jobs. PBS template `scripts/hpc/run_four_model.pbs` can execute
a JSON argument file after the user checks current queue/environment/allocation;
its default walltime is a resource ceiling, not a verified runtime prediction.

## CLUE selection and fairness limits

Every route gets 17 predeclared candidates (the historical linkage sweep also
had 17 thresholds); each is scored on all 1,200 validation events by mean-event
ARI. First candidate wins exact ties. Same raw LC energies and flat(.5) density
kernel; outlier labels remain -1. Failures abort completion, never drop events.
This is a fixed modest calibration screen, not proof of best achievable CLUE.
Raw candidates use inherited z weight .1043; the learned candidates use Euclidean
space. Use --grid candidate-list.json to predeclare a different search BEFORE
scoring, and use equal search budgets across routes. With --common-controls,
the code requires 17 candidates in the raw grid too. Native algorithm timing is
not directly comparable with the benchmark's Python CLUE prototype.

All primary summaries are development-validation results: historical checkpoints
and readout settings both see validation. Nothing here claims an unseen-test
comparison. Tuning/reporting on different val halves would change the historical
protocol; do that only as a separately labelled future experiment. The original
800 test events remain closed.

## V3 data contract

Each complete run has RUN.json (status complete), source/config/checkpoint hashes,
exact manifest, calibration sweep and frozen CLUE parameters. Pilots/incomplete
runs are rejected by the index builder. Each route contains ALL 1,200 NPZ shards:
raw representation, unit representation, actual CLUE points, exact physical XYZ,
original features, LC E, hard truth, predicted labels, selected indices, event ID,
common sampled pair indices/scores and available GEN arrays. Learned Max shards
also contain average_linkage_reco; archived control shards replay their saved
linkage cutoffs. Pure XYZ is not a learned latent space; its primary latent AUC
is undefined. Embedding axes of independently trained models are not aligned.

CSV companions include per-event metrics/outliers/unknown energy, truth-multiplicity
summaries, energy-weighted truth/reco geometry in physical/raw/unit spaces, shower
fragmentation and merges. Training preserves loss curves, batch-order digests,
optimizer-step counts, best/last and 20-epoch checkpoints. Retain ALL companions;
CSV summaries alone are insufficient for V3 event displays or rebinning.

```bash
python run.py comparison-index --source-run "$REF" --pure-run "$OUT/pure-and-controls" \
  --matched-run "$OUT/max-matched" --recipe-run "$OUT/max-recipe" \
  --output "$OUT/v3-index"
```

This verifies cohort/order and every shard checksum, then writes V3_INDEX.json
and four_families.csv. Primary four families keep historical Transformer and
EdgeConv average-linkage results, pure CLUE, matched Max+CLUE. Recipe Max and
common-CLUE controls are supplementary routes. Build the V3 notebook from this
index and the original V2; the index is not a finished or executed notebook.
Original V2 files remain unchanged. No new physics results were generated here.

Index verification also checks all recorded companion/checkpoint hashes. With --common-controls the raw grid must contain 17 candidates to preserve its common calibration budget.

Before accepting common-CLUE controls, the runner also replays each archived
checkpoint with its SAVED average-linkage threshold and the historical batch
size. Key counts, ARI, matching scores and sampled cosine AUC must agree with
the saved historical summary within absolute tolerance 1e-7. A discrepancy writes
`*_historical_replay.json` and aborts completion. This is intended to expose,
rather than hide, the previously recorded cache/main-evaluation discrepancy;
this implementation alone does not resolve that historical issue.

## SpatialTransformer route and eval outputs

`spatial-clue` trains the SpatialTransformer (`src/spatial_transformer.py`) on the
same reference cohort, loss, schedule and budget as matched Max. It needs no
CaloEmbed checkout. Checkpoints go to `spatial_transformer/`; the exported route is
`spatial_infonce`, clustered with CLUE on unit-normalised embeddings and with the
tuned average-linkage cut. `--out-dim` sets the latent dimensions (default 3) and
`--spatial-dropout` the encoder dropout (default 0.1).

```bash
python run.py spatial-clue --source-run "$REF" --data-dir "$DATA" \
  --device cuda --pilot-only --output "$OUT/pilot-spatial"
python run.py spatial-clue --source-run "$REF" --data-dir "$DATA" \
  --device cuda --output "$OUT/spatial"
```

## Eta-phi Transformer route

`eta-phi-clue` trains the reference benchmark Transformer configuration
(`src/eta_phi_transformer.py`, reusing the pinned `models.Block`) with three
inputs derived from each LC position, as in the GeoTransformer recipe:

- `eta = asinh(z / rho)`, the pseudorapidity, with `rho = sqrt(x^2 + y^2)`;
- `sin(phi)` and `cos(phi)`, the azimuth around the beam without its wrap at ±π.

The seven inputs are `x/300, y/300, z/300, log1p(E), eta, sin_phi, cos_phi`.
By default the learned pairwise attention bias is driven by differences of
`x/300, y/300, z/300, eta, sin_phi, cos_phi`; `--no-geometry-bias` keeps only the
extra inputs. Width, depth, heads, output dimension and dropout come from the
reference run's `models.transformer`. Checkpoints go to `eta_phi_transformer/`;
the exported route is `eta_phi_infonce`, scored like `spatial_infonce`.
### From a fresh CX3 account

Your own account needs the data, a matching Python and native CLUE; the
historical reference under another account is not required, because the
registered cohort is reproducible from the data (the regenerated
`manifest.json.gz` matches the registered SHA-256 byte for byte).

1. On your Mac: `bash scripts/hpc/upload_inputs_from_mac.sh USER@login.cx3.hpc.imperial.ac.uk`
   copies `closeby_layer_clusters` and the PyPI CLUEstering 2.14.0 source to
   your CX3 `hgcal_shared` checkout (git-ignored `CLUEEEE/` and `local/builds/`)
   over one login and checks every file's SHA-256.
2. On CX3, at the repository root: `uv sync --frozen` (torch 2.1.2, NumPy 1.25.1,
   SciPy 1.11.1). Then install native CLUE, either the wheel
   (`uv pip install --python .venv/bin/python CLUEstering==2.14.0`, glibc >= 2.34)
   or a source build from the benchmark root:
   `qsub -v HGCAL_BUILD_PYTHON=python3 scripts/hpc/build_cluestering_cpu.pbs`.
3. From the benchmark root: `bash scripts/hpc/queue_eta_phi.sh --check`, then
   `--submit`. The check loads the same modules as the jobs (the PyTorch module
   plus `HGCAL_RUNTIME_MODULES`, default the Boost that native CLUE links against)
   and verifies the runtime, CLUE and the regenerated manifest before anything is
   queued. Submission queues a new reference pair (100 epochs,
   uncapped, dropout 0, microbatch 8; skipped if `HGCAL_REFERENCE_RUN` names an
   existing reference), the reference's common-CLUE controls, the eta-phi pilot and
   both eta-phi runs, with dependencies. Everything goes under
   `HGCAL_ETA_PHI_OUT` (default `results/eta-phi-YYYYMMDD` in the benchmark, git-ignored), with logs and
   `SUBMISSIONS.tsv`. A new reference, like the historical one, also scores the
   test split; the eta-phi and CLUE routes never open it.

Variants (`--inputs`, `--bias`) reuse the same reference and training settings:

| Variant | `--inputs` | `--bias` | Pairwise attention bias |
|---|---|---|---|
| `bias` (default) | `eta-phi` | `eta-phi` | MLP of Δx, Δy, Δz, Δη, Δsin φ, Δcos φ |
| `no-bias` | `eta-phi` | `none` | none (`--no-geometry-bias` is an alias) |
| `euclidean` | `benchmark` | `euclidean` | MLP of the 3D distance between LCs (x/300 units) |

To add variants against an existing reference without retraining it, choose the
jobs with `HGCAL_ETA_PHI_VARIANTS` and `HGCAL_ETA_PHI_STAGES` (the pilot uses the
first variant's flags; drop `controls` if the reference already has them):

```bash
HGCAL_REFERENCE_RUN=/path/to/reference/full-... HGCAL_ETA_PHI_OUT=$PWD/results/eta-phi-euclidean \
HGCAL_ETA_PHI_VARIANTS=euclidean HGCAL_ETA_PHI_STAGES=pilot \
  bash scripts/hpc/queue_eta_phi.sh --submit
```

Run the default and `--no-geometry-bias` variants, then pull both back and
analyse them with `notebooks/eta_phi_hpc_results.ipynb` (set `HGCAL_ETA_PHI_OUT`
to the queue folder, or individual paths via `HGCAL_ETA_PHI_RUN`, `HGCAL_ETA_PHI_NO_BIAS_RUN`, `HGCAL_EUCLIDEAN_RUN`, `HGCAL_REFERENCE_RUN` and,
for the reference Transformer's CLUE readout, a `pure-clue --common-controls`
run in `HGCAL_PURE_RUN`).

```bash
python run.py eta-phi-clue --source-run "$REF" --data-dir "$DATA" \
  --device cuda --pilot-only --output "$OUT/pilot-eta-phi"
python run.py eta-phi-clue --source-run "$REF" --data-dir "$DATA" \
  --device cuda --output "$OUT/eta-phi"
```

Every `pure-clue`, `max-geo-clue`, `spatial-clue` and `eta-phi-clue` run now ends by writing
`eval_outputs/<route>/` after `RUN.json` is complete. These files are derived from
the shards and are not listed in the pinned artifacts. matplotlib and seaborn are
checked before any data is read; pass `--no-eval-outputs` in an environment without
them. For a run that already exists:

```bash
python run.py eval-outputs --run "$OUT/max-matched"
qsub -v HGCAL_EVAL_RUN="$OUT/max-matched" scripts/hpc/run_eval_outputs.pbs
```

To overlay routes from different runs on the same plots, run `eval-outputs` for
each run first, then name each route with a label. A run with several routes,
such as `pure-and-controls`, needs `:ROUTE`:

```bash
python run.py eval-compare --output "$OUT/comparison" \
  --series "transformer=$OUT/pure-and-controls:transformer_clue" \
  --series "eta-phi + bias=$OUT/eta-phi" \
  --series "eta-phi inputs=$OUT/eta-phi-no-bias"
```

It writes `comparison_<clustering>_by_multiplicity.png` and matching metrics JSON
for each readout present in at least two routes, plus spread- and cosine-ratio
overlays. Routes scored on different validation events are rejected.

`agglomerative` reclusters the labelled LCs with `hgcal/clustering/` at
`--distance-threshold` (default 0.05, cosine average linkage); `average_linkage`
scores the labels the run itself saved. `scripts/hpc/run_four_model.pbs` accepts
`spatial-clue`, `eta-phi-clue` and `eval-outputs` argument lists. To use the uv environment on HPC,
run `uv sync --frozen` at the repository root and set `HGCAL_PYTHON` to its
`.venv/bin/python`.
