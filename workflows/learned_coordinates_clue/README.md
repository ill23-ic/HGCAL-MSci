# Learned 3D coordinates followed by hard CLUE

This runner uses the independently written LC contract and frozen selections in
`hgcal/data/`, and the workflow-local `local_attention.py` encoder (including kNN).
These were extracted from the original grouping lab; its historical copies remain
unchanged. It imports neither supplied
CLUEEEE model code nor CaloEmbed. It never imports Soft-CLUE. The only change to the
existing encoder is an optional unnormalised output; the old default is preserved.

`train_and_cluster.py` implements both the event preparation and training
commands. See `tests/` for the model and clustering checks and `scripts/hpc/`
for the environment setup and PBS job. From repository root, open the options
with `python run.py learned-clue --help`. Pair diagnostics call
`hgcal.metrics.partition` with the original zero-when-undefined F1 convention;
new run metadata records the metric version and scoring protocol.

## Data decision

The original supplied data were accessible read-only at
`/Users/tinlokisaaclai/Library/CloudStorage/OneDrive-ImperialCollegeLondon/HGCAL/CLUEEEE/closeby_layer_clusters`.
The extraction manifest names
`/eos/cms/store/group/dpg_hgcal/comm_hgcal/mmarriot/ic/closeby_pions_pu0/closeby`
and successful output paths under `/afs/cern.ch/work/b/bmaier/public/clueeee/`.
This supports a connection to Max's EOS production and a supplied extraction in
Benedikt's work area. It does **not** establish who generated or sent the archive,
the CMSSW version, detector geometry, or identity with either d5 or d7.
The original extraction code and ROOT inputs are absent from the supplied snapshot.

The supplied notebook says that `gen_idx` identifies the largest stored shared-energy
contributor and that CP-to-GEN matching was inferred from kinematics. This procedure
cannot be independently verified from the JSON alone. `-1` means unknown association.
Notebook conventions identify positions as cm; the stored JSON has no units metadata
and energy units remain unverified. Do not interpret `delta10` as a confirmed distance.

The new full scan found 100 chunks, 10,000 events, 16,237,183 LCs, 29 unknown labels,
and no repeated `(run,lumi,event)` tuple. All LC positions/energies were finite,
energies nonnegative, arrays aligned, and labels valid event-local generator indices.
There are four 25-chunk samples, `n2_delta10` through `n5_delta10`, with 100 events/chunk.
The per-file inventory and hashes are in ignored `local/pilot-data/`.

| Available supplied JSON | Max's pinned HDF5/training | Consequence |
|---|---|---|
| LC x/y/z/E | LC x/y/z/energy | Inputs support this independent pilot |
| One event-local GEN index/LC | `truth/argmax_cp_idx`, `argmax_fraction` | Different truth target; cannot invent fractional truth |
| Generator kinematics | CP raw energies, CP PDG IDs, offsets | GEN energy is not CP deposited energy |
| No LC eta/phi, fractions, layer, TICL tracksters | Explicit LC eta/phi and additional truth/reconstruction information | No drop-in HDF5 replacement or TICL comparison |
| Closeby pions, PU0 as recorded in manifest | Configured d7 `1M_2_10_pi_e_d7p5_E10_300`, older d5 references | No claim of matching mixed e/π production |

Use this supplied dataset for the requested personal research smoke/pilot. Dataset
publication or redistribution permissions are not established. Supplied code/data,
checkpoints and results stay outside Git; nothing is pushed by these commands.

## What is adapted from Max's approach

Inspected clean external CaloEmbed at
[`e4eeb293`](https://github.com/mmarriot/CaloEmbed/tree/e4eeb293a71e35a403884183c32b0d2e194581d4),
especially `training/src/models/geo_transformer.py`, `training/src/data.py`,
`training/configs/geo_transformer.yaml`, `caloembed/data/loader.py`, and the CLUE wrapper.
No declared licence was found in that checkout. No CaloEmbed source is copied here.

Max's configured model uses seven features (x/y/z/log energy/eta/sin phi/cos phi),
global geometry-biased attention, 128 hidden units, six layers, eight heads, raw 3D
outputs and an energy/purity-weighted discriminative margin loss. It is a useful
architectural reference, not an interchangeable checkpoint or a validated result.

This smaller adaptation uses four label-blind features: energy-centred xyz scaled by
[20,20,50], and log1p(E)/2. The graph uses xyz/[10,10,30], k=16, self attention and
learned relative-position bias, two layers, width 64, four heads and raw R³ output.
There is no unit-sphere normalisation. Neighbour lookup still costs O(N²); this is
one reason for the explicitly documented node cap.

The independent hinge objective averages over event-local known groups, penalising
LC radius beyond 0.5, centre separation below 3 and mean squared centre norm with
coefficient 0.001. It uses uniform points and equal group weighting: JSON has no
fractional truth to justify Max's purity ramp. Unknown nodes enter the encoder and
density readout but contribute no supervised loss. Neither truth nor generator
kinematics enter features, graph, node selection, weights or clustering.

Hard readout calls **CLUEstering 2.14.0, CPU serial**, Euclidean metric, flat(0.5),
dc=1, rhoc=1, outlier_distance=3, seeding_distance=3, raw LC E weights. These are
fixed smoke parameters, not optimised detector settings. This is not the in-house
NumPy CLUE approximation and not TICL CLUE3D.

## Frozen split and scope

Within each sample, sort chunks by SHA256 of `42:relative_path`, assign the first
17 to train, next 4 to validation, last 4 to test: **6,800 / 1,600 / 1,600 events**.
`prepare` verifies every raw record, rejects duplicate CMS event IDs and saves file
hashes. Training verifies those hashes and reads only train/validation events.
Its prefix is round robin across samples and chunks, with recorded event keys and
label-blind uniform LC selections, fixed across epochs and shared by every readout.

Smoke: 8 train, 4 validation, 256 LCs/event, 2 epochs. Pilot: 1,024 train, 128
validation, 512 LCs/event, 5 epochs. Actual full raw events are usually much larger.
Checkpoint selection uses validation margin loss. Validation hard-CLUE pair F1,
LC assignment fraction, known-energy coverage and cluster counts are diagnostics.
Outliers never count as a single reconstructed shower. The raw scaled-xyz,
untrained-latent, all-merged and all-outlier checks expose trivial solutions;
untuned raw/latent settings cannot establish superiority.

The held-out split is **new and exploratory**: the supplied archived training run
may already have seen these events. No test predictions are made here; auditing
test schema/identities/hashes is distinct from fitting or scoring it. Publication
would need verified upstream event independence and a genuinely unused test sample.

## Transfer from this Mac

The commands below record the earlier transfer workflow with updated source paths.
Do not run them over an existing HPC working tree as part of this cleanup. For a new
deployment, use a separate checkout and verify remote paths first. No remote transfer
or environment setup was performed during the reorganisation.

```bash
cd '/Users/tinlokisaaclai/Documents/ChatGPT/Master Project/HGCAL-MSci'
HPC_HOST=ill23@login.cx3.hpc.imperial.ac.uk
ssh "$HPC_HOST" 'mkdir -p "$HOME/HGCAL/HGCAL-MSci/local/pilot-data"'
rsync -av --exclude='__pycache__/' --relative ./run.py ./workflows/learned_coordinates_clue \
  ./hgcal/__init__.py ./hgcal/data ./hgcal/metrics \
  "$HPC_HOST:HGCAL/HGCAL-MSci/"
rsync -av local/pilot-data/ "$HPC_HOST:HGCAL/HGCAL-MSci/local/pilot-data/"
ssh "$HPC_HOST"
```

The data were previously intended for `~/HGCAL/CLUEEEE/closeby_layer_clusters` on
RCS. Their remote presence was not verified in this session. If absent, **on the Mac**:

```bash
HPC_HOST=ill23@login.cx3.hpc.imperial.ac.uk
ssh "$HPC_HOST" 'mkdir -p "$HOME/HGCAL/CLUEEEE/closeby_layer_clusters"'
rsync -av \
  '/Users/tinlokisaaclai/Library/CloudStorage/OneDrive-ImperialCollegeLondon/HGCAL/CLUEEEE/closeby_layer_clusters/' \
  "$HPC_HOST:HGCAL/CLUEEEE/closeby_layer_clusters/"
```

## On RCS: setup and smoke, then pilot

RCS documents [password SSH login](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/getting-started/using-ssh/)
and [PBS single-GPU requests](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/queues/gpu-jobs/).
The read-only SSH attempt here reached the service but failed authentication;
no remote environment, current module list, scheduler state or training was inspected.
The default PyTorch module below is from this project's prior RCS setup evidence,
not freshly verified. Override `HGCAL_MODULE` if the account's available module changed.

```bash
cd "$HOME/HGCAL/HGCAL-MSci"
command -v qsub
test -f "$HOME/HGCAL/CLUEEEE/closeby_layer_clusters/n2_delta10/chunk00/nano_v3_lc_all.jsonl.gz"
bash workflows/learned_coordinates_clue/scripts/hpc/setup_environment.sh
SMOKE_JOB=$(qsub -l walltime=00:15:00 -v HGCAL_MODE=smoke workflows/learned_coordinates_clue/scripts/hpc/train_and_cluster.pbs)
echo "$SMOKE_JOB"
qstat -u "$USER"
```

The setup creates a separate `local/pilot-venv` with the cluster's CUDA PyTorch and
NumPy 1.26.4. It installs binary wheels only, never compiling on a login node. The
official [2.14.0 PyPI file list](https://pypi.org/pypi/CLUEstering/2.14.0/json)
includes Python 3.11 Linux x86_64 wheels requiring glibc >=2.34. If this RCS image
is older or the module is missing, setup fails clearly: retain the log and use a
compatible supported image/module or arrange a CPU build allocation. Do not silently
replace established CLUE with the local approximation. CUDA training itself is only
tested inside the smoke allocation; installed CLUE only needs its CPU serial backend.

After the smoke leaves the queue, use its returned job ID in the output directory:

```bash
cat "local/hardpilot-smoke-${SMOKE_JOB}/summary.json"
cat "local/hardpilot-smoke-${SMOKE_JOB}/history.jsonl"
cat "local/hardpilot-smoke-${SMOKE_JOB}/baseline_check.json"
```

Require `status=complete`, two finite epochs, positive finite gradient norms,
successful checkpoint reload, four prediction records and expected event selections.
Check PBS output for failures (`qstat -xf <JOBID>` when supported). A queued job,
created output directory or checkpoint alone does not establish success.
Then submit the bounded pilot, which requests one GPU for at most one hour:

```bash
qsub -v HGCAL_MODE=pilot workflows/learned_coordinates_clue/scripts/hpc/train_and_cluster.pbs
```

Do not submit both until smoke is complete. PBS enforces walltime; a killed job
can leave `run.json` at `started` and partial history. Treat it as incomplete.
Job-specific directories prevent overwrite. No automatic resubmission is enabled.

If frozen manifests were not transferred, prepare them in a **CPU allocation**, not
through training on a login node (omit this when using the supplied manifests):

```bash
qsub -I -l select=1:ncpus=1:mem=4gb -l walltime=00:15:00
cd "$HOME/HGCAL/HGCAL-MSci"
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
local/pilot-venv/bin/python run.py learned-clue prepare \
  --data "$HOME/HGCAL/CLUEEEE/closeby_layer_clusters" --output local/pilot-data
```

## Repeat the small local CPU check

The Mac project `.venv` now has PyTorch 2.6.0 alongside the existing CLUEstering
build and NumPy 2.2.6. It is separate from the documented HPC module stack.
Use a fresh output directory for every run:

```bash
cd '/Users/tinlokisaaclai/Documents/ChatGPT/Master Project/HGCAL-MSci'
MPLCONFIGDIR="$PWD/local/mpl-cache" .venv/bin/python run.py learned-clue train \
  --data '/Users/tinlokisaaclai/Library/CloudStorage/OneDrive-ImperialCollegeLondon/HGCAL/CLUEEEE/closeby_layer_clusters' \
  --prepared local/pilot-data --output local/hardpilot-cpu-repeat \
  --device cpu --epochs 2 --train-events 8 --val-events 4 --max-nodes 256
python -m pytest -q workflows/learned_coordinates_clue/tests/test_learned_coordinates.py
python -m unittest discover -s tests -v
```

Every run records configuration, versions, source hashes, Git state, dataset hashes,
event/LC selections, epoch losses and gradients, baseline checks, a reloadable state
dictionary, predictions and a final status. All results live under ignored `local/`.

## Scientific limit

This is a trainable software pilot on supplied simulated LC records with simplified
hard labels, not synthetic toy data and not validated detector reconstruction.
It does not reproduce Max's real-data baseline, prove improved clustering, measure
fraction-weighted purity/efficiency or energy response, validate CP-to-GEN matching,
cover pileup/EM showers, or establish TICL integration. Those require verified
production/truth provenance, full-event evaluation and separately tuned raw/learned
CLUE parameters on validation before one frozen unseen-test evaluation.
