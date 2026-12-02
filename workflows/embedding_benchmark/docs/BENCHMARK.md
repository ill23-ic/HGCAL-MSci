# CLUEEEE Transformer and DynamicEdgeConv benchmark

> Paths updated on 27 November 2026. Run commands from the benchmark root
> (the directory containing `run.py`). For deployment, set `CODE` to a new
> structured release directory; see [deployment](DEPLOYMENT.md). Scientific
> evidence and verification limits below retain their recorded dates.

For the uncapped 100-epoch run with an automatic memory/runtime pilot and an
effective batch of eight events, see [UNCAPPED100.md](UNCAPPED100.md).

The global Transformer has **415,235** trainable parameters. The CML-style DynamicEdgeConv adaptation on CLUEEEE has **365,315**. Both start fresh with identical initial weights in the shared 4→128→128 stem, pre-LayerNorm residual blocks, 128→256→128 GELU FFNs, dropout placements, and LayerNorm→3D head. Each uses three blocks. The Transformer mixer uses eight-head self-attention across the entire event, with no positional bias. The GNN mixer rebuilds Euclidean kNN from each block’s current normalized features within each event. It uses up to 24 non-self neighbours, a 256→128→128 edge MLP with ELU on `[h_i, h_j - h_i]`, max aggregation, and an ELU on the pooled result. A singleton has a zero EdgeConv update and still runs through the stem, FFNs and head. Each attention mixer has 66,048 parameters and each EdgeConv mixer has 49,408.

CML’s `main.py` instantiates three layers at width 64, dropout 0.01, a four-dimensional head and `k=24`. Its `model.py` supplies the message MLP, max aggregation and ELU. The benchmark preserves the dynamic graph and message rule, with the matched width, head, residual scaffold and training recipe above. The checked-out MSci EdgeConv also implements the same message rule and layerwise graph updates. [CML model](https://github.com/mmarriot/CML-/blob/HEAD/model.py), [CML training entry point](https://github.com/mmarriot/CML-/blob/HEAD/main.py), [MSci EdgeConv](https://github.com/ill23-ic/HGCAL-MSci/blob/HEAD/hgcal_lab/hgcal_lab/models/dynamic_edgeconv.py).

Both models see `x/300, y/300, z/300, log1p(E)`. The seed-42 file split uses sorted paths grouped by the first directory, with a shared NumPy RNG, validation first, test second and the remaining files for training. The sample fractions are approximately 80/12/8. A run scans the active splits once, failing on any duplicate `(run, luminosityBlock, event)`. The manifest records the split, exact sorted zero-based LC indices, source row and a raw record digest for every scanned event. The default 256-LC cap samples uniformly without replacement with a seed derived from the event identity and run seed. `--lc-cap 0` keeps every LC. Uncapped attention, kNN and clustering have quadratic memory or compute costs. An uncapped run can use a smaller shared batch size. [Louis’s preprocessing and split](https://github.com/KingL0ui5/HGCAL/blob/HEAD/data.py), [plain Transformer](https://github.com/KingL0ui5/HGCAL/blob/feat/basic_transformer/models/transformer.py).

Padding comes from event lengths. Every selected LC in an encoded event has a real feature row, including LCs with unknown truth. InfoNCE uses known `gen_idx` values within each event. It excludes self-pairs and unknown LCs from the anchors, positives and denominators. Embeddings are L2-normalized and scored in FP32 at temperature 0.1. The original reduction averages positive log probabilities within each anchor, then valid anchors within each event, then events including zero contributions for events with no positives. Batches with no positives skip the optimizer and scheduler updates. Both models use the same epoch permutations and batch boundaries. Each epoch’s order hash and optimizer update count are recorded and checked for agreement between models. [Louis’s InfoNCE](https://github.com/KingL0ui5/HGCAL/blob/HEAD/losses/infonce.py), [Louis’s geometric training loop](https://github.com/KingL0ui5/HGCAL/blob/HEAD/train/geo_train.py).

Full defaults are 20 epochs, eight events per batch, AdamW at `3e-4`, matrix-only weight decay of 0.01, 5% warmup followed by cosine decay over the planned nonempty updates, and gradient clipping at 1.0. Both encoders default to FP32. `--bf16` enables CUDA BF16 for both encoders on a compatible device while InfoNCE stays FP32. Best checkpoints use minimum mean validation InfoNCE. Last checkpoints are replaced atomically after the first batch, every 100 batches by default, at epoch end, and on a cooperative termination during training. Each contains weights, optimizer, scheduler and progress. A hard kill can leave up to one checkpoint interval of updates unwritten.

## Evaluation

- Build one average-linkage cosine tree from **all selected LCs** per event and model. Zero vectors have cosine similarity zero with other LCs. Both models use the same predeclared grid from 0.005 through 2.0 and a minimum cluster size of one by default. Cut each validation tree on the grid and choose the largest mean event ARI, resolving equal scores with the smallest threshold. Write both thresholds before test inference. The full-mode scan reads test records for the identity audit and cache. Tuning and model selection consume only train and validation records.
- ARI and pair precision/recall use known-truth LCs. Each LC rejected by the minimum cluster size is its own singleton for these scores. ARI is the mean over events with at least two labelled LCs. Pair precision is shared same-cluster same-shower pairs divided by all predicted same-cluster pairs. Recall divides the same numerator by all true same-shower pairs. Split summaries pool pair counts.
- Count labelled reco objects with at least one known-truth LC and truth showers represented by a selected labelled LC. The primary reco/truth ratio pools these counts. Report all reco objects, unknown-only objects, selected unknown LC energy and the part captured by accepted reco objects separately.
- For one-to-one shower matching, shared energy is the sum of **linear LC energy** in the intersection. An eligible edge needs positive shared energy and at least **70% of that truth shower’s selected labelled LC energy** and **50% of that reco object’s selected labelled LC energy**. Both cuts are inclusive. Truth energy includes labelled LCs rejected by clustering. Assignment maximizes the number of eligible one-to-one matches, then total shared energy. Efficiency divides matches by truth showers. Purity divides matches by labelled reco objects. Split summaries pool the denominators. The threshold cuts are shared CLI settings.
- The legacy efficiency credits each truth shower if any accepted reco object contains at least 70% of its selected labelled LC energy. Multiple truths can get credit from the same reco object. Legacy purity uses a score below 0.2, where the score is one minus the maximum sum of **squared LC energies** shared with a truth shower divided by the sum of squared labelled LC energies in the reco object. These legacy formulas score the labelled subset of the benchmark’s clustering. CaloEmbed’s purity uses a related squared-energy score and its efficiency can aggregate the coverage of several reco objects pointing to the same truth. [Louis’s reconstruction counts](https://github.com/KingL0ui5/HGCAL/blob/feat/basic_transformer/evals/reco_metrics.py), [Louis’s clustering](https://github.com/KingL0ui5/HGCAL/blob/HEAD/clustering/agglomerative.py), [CaloEmbed physics metrics](https://github.com/mmarriot/CaloEmbed/blob/e4eeb293a71e35a403884183c32b0d2e194581d4/caloembed/metrics/physics.py).
- Cosine ROC AUC is computed independently of clustering, using up to 256 unique unordered same-shower pairs and 256 different-shower pairs per event. Each pair is within one event. Both models score the exact same sampled pairs. The summary pools these pairs, and the multiplicity table groups by the number of distinct known truth labels **before** the LC cap. Scoring denominators use only showers represented after selection. AUC requires both classes, pair ratios and shower ratios require nonzero denominators, and ARI requires two labelled LCs. Undefined values are blank in CSV and null in JSON. Empty and singleton events remain in event and energy counts.

## Imperial CX3

The PBS request follows [Imperial’s GPU job guide](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/queues/gpu-jobs/). The candidate PyTorch module is checked on CX3 before submitting. Override `HGCAL_MODULE` with an available CUDA build providing Python 3.11 or newer and PyTorch 2.1 or newer. Setup uses the module directly if PyTorch, NumPy and SciPy pass the import and ABI checks. If necessary, it adds NumPy and SciPy in a project-local venv under `.cx3-venvs/`. The loaded module supplies PyTorch in either case. [Imperial module commands](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/applications/).

### Mac — upload the runtime files and connect

```bash
# From this checkout's benchmark root; choose a NEW delivery directory.
python run.py release --output /ABSOLUTE/NEW_DELIVERY
# Review NEW_DELIVERY/README.md and its upload helper before any transfer.
```

### CX3 login shell — check the module and prepare

```bash
cd "$CODE"  # new structured release directory, not the historical working tree
export HGCAL_MODULE=PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
module -t avail PyTorch 2>&1
module show "$HGCAL_MODULE" && bash scripts/hpc/setup_cx3.sh
```

If the candidate is unavailable, set `HGCAL_MODULE` to the exact available module name and repeat the last command. The preflight prints the Python, PyTorch, CUDA build, NumPy and SciPy versions. Run data scans and training through PBS.

To reuse the HGCAL virtual environment from the earlier CX3 baseline, set its interpreter before running preflight. It uses the same PyTorch module. With `HGCAL_PYTHON` set, setup only checks that interpreter's dependencies.

```bash
export HGCAL_PYTHON=/rds/general/user/ill23/home/HGCAL/HGCAL-MSci/local/venv/bin/python
bash scripts/hpc/setup_cx3.sh
```

Add `,HGCAL_PYTHON=$HGCAL_PYTHON` to the quoted `qsub -v` argument in both submissions below to use the same interpreter on the compute node.

### CX3 login shell — submit smoke and check its result

```bash
smoke_job=$(/opt/pbs/bin/qsub -N hgcal_smoke -l walltime=00:30:00 \
  -v "HGCAL_MODE=smoke,HGCAL_MODULE=$HGCAL_MODULE" scripts/hpc/run_cx3.pbs) &&
  printf '%s\n' "$smoke_job" | tee .last-smoke-job
```

```bash
smoke_job=$(cat .last-smoke-job)
/opt/pbs/bin/qstat -x -f "$smoke_job"
tail -n 30 "results/$smoke_job/job.log"
if grep -q '^PASS smoke cuda ' "results/$smoke_job/job.log"; then
  cat "results/$smoke_job"/smoke-*/PASS.json
fi
```

A passing smoke log ends with `PASS smoke cuda`. The marker contains a CUDA device and GPU model, positive optimizer-step counts for both models, and validation thresholds after reloading both best checkpoints. Smoke opens only training and validation files for up to 64 train and 32 validation events. Full mode uses all 100 files in place.

### CX3 login shell — submit full after smoke passes

Use the same `HGCAL_MODULE` as the passing smoke. The walltime can be changed on the `qsub` line. The script requests one GPU, four CPUs and 24 GB of host memory.

```bash
smoke_job=$(cat .last-smoke-job)
if grep -q '^PASS smoke cuda ' "results/$smoke_job/job.log"; then
  full_job=$(/opt/pbs/bin/qsub -N hgcal_full -l walltime=12:00:00 \
    -v "HGCAL_MODE=full,HGCAL_MODULE=$HGCAL_MODULE" scripts/hpc/run_cx3.pbs) &&
    printf '%s\n' "$full_job" | tee .last-full-job
fi
```

```bash
full_job=$(cat .last-full-job)
/opt/pbs/bin/qstat -x -f "$full_job"
tail -n 30 "results/$full_job/job.log"
if grep -q '^PASS full cuda ' "results/$full_job/job.log"; then
  cat "results/$full_job"/full-*/evaluation/comparison.md
fi
```

For shared overrides, export an argument string such as `HGCAL_ARGS='--lc-cap 0 --batch-size 1 --epochs 20'` and add `,HGCAL_ARGS` inside the `qsub -v` value. Arguments are split on whitespace. The default commands above use the 256-LC cap for both jobs.

### Mac — retrieve the full result directory

```bash
# From this checkout's benchmark root; choose a NEW delivery directory.
python run.py release --output /ABSOLUTE/NEW_DELIVERY
# Review NEW_DELIVERY/README.md and its upload helper before any transfer.
```

Each PBS job keeps `job.log` alongside its unique run directory. Start with the side-by-side table in `evaluation/comparison.md`, the machine-readable `evaluation/comparison.csv` and `evaluation/summary.json`, and `evaluation/by_truth_multiplicity.csv`. The same directory holds the per-event CSVs, validation sweep and frozen thresholds. The parent run holds `manifest.json.gz`, `config.json`, the checkpoint and loss-curve files for each model, and `PASS.json`.

## 60-epoch sweeps on CX3

Run these from the benchmark directory on the login node after uploading the updated runtime files and the `scripts/sweeps/` folder.

```bash
export HGCAL_MODULE=PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
export HGCAL_PYTHON="$HOME/HGCAL/HGCAL-MSci/local/venv/bin/python"
bash scripts/sweeps/submit.sh --dry-run
bash scripts/sweeps/submit.sh
```

The launcher submits 11 PBS jobs, each with 60 epochs, seed 42 and eight events per batch for both models. Each sweep uses the shared baseline and two variants.

| Sweep | Baseline | Variants |
| --- | --- | --- |
| LC cap | 256 | 512, 1028 |
| Temperature | 0.1 | 0.05, 0.2 |
| Embedding dimension | 3 | 8, 16 |
| Encoder blocks | 3 | 4, 6 |
| EdgeConv neighbours | 24 | 12, 48 |

The neighbour setting applies to EdgeConv. Each neighbour job also trains the paired Transformer. For a single sweep and its baseline, pass `cap`, `temperature`, `embedding`, `blocks` or `neighbors` to the launcher. The default request is two hours per job. Set `HGCAL_SWEEP_WALLTIME` to override it. The launcher prints the path to `results/sweep60-*/jobs.tsv`, with each job's PBS ID and arguments. Look up the job's validation and test metrics in `results/<PBS job ID>/full-*/evaluation/comparison.csv`. Use validation metrics to choose settings.

## Geometry, cap and capacity follow-up

The `scripts/sweeps_round2/` launcher submits nine paired jobs with a cap-1028 baseline, 60 epochs, batch size 8, seed 42 and temperature 0.1. The baseline has three blocks, a 3D head, dropout 0.1 and EdgeConv k=24.

| Job | Change from this baseline |
| --- | --- |
| hg2base | Reference |
| hg2geom | Learned pairwise XYZ attention bias for the Transformer |
| hg2c2048 | LC cap 2048 |
| hg2b4 / hg2b6 | Four / six blocks in both encoders |
| hg2d8 / hg2d16 | Eight / sixteen output dimensions |
| hg2drop0 / hg2drop05 | Dropout zero / 0.05 |

The geometry MLP maps scaled coordinate differences through 32 SiLU units to eight head-specific biases, shared across Transformer blocks. Its final layer starts at zero. Query chunks of 256 use activation checkpointing during training. Adding the geometry module preserves the random-number state used to initialize the paired GNN. The full attention bias and pairwise distance calculations still grow quadratically with LC count.

Upload the updated runtime and both launcher folders from your Mac.

```bash
# From this checkout's benchmark root; choose a NEW delivery directory.
python run.py release --output /ABSOLUTE/NEW_DELIVERY
# Review NEW_DELIVERY/README.md and its upload helper before any transfer.
```

Then run these commands on the CX3 login node.

```bash
cd "$CODE"  # new structured release directory, not the historical working tree
export HGCAL_MODULE=PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
export HGCAL_PYTHON="$HOME/HGCAL/HGCAL-MSci/local/venv/bin/python"
bash scripts/sweeps_round2/submit.sh --dry-run
bash scripts/sweeps_round2/submit.sh
```

The default walltime is four hours per paired job. Set `HGCAL_SWEEP_WALLTIME` to override it. IDs and arguments are recorded in `results/round2-*/jobs.tsv`. Each PBS job writes into `results/<job ID>/`. The previous analysis notebook discovers the first-round `sweep60-*` records. Use the new `round2-*` manifest when adding these experiments to analysis.

## Local tests and checkpoint evaluation

The tests run with a Python interpreter that has PyTorch, NumPy and SciPy available.

```bash
python run.py test -v
```

To re-evaluate the two saved best checkpoints, run the following in an allocated compute job or locally against the original files. It rebuilds the manifest, checks raw records and exact LC selection, and writes into a fresh subdirectory of the specified run. Pass `--device cpu` for a local CPU run.

```bash
python run.py train-pair evaluate --run-dir /path/to/run --data-dir /path/to/original/data --device cuda
```

An interruption can leave a partial `last.pt` that still loads. For individual checkpoint inspection, call `torch.load(path, map_location="cpu", weights_only=True)`, construct `Encoder(ModelConfig(**state["model_config"]))`, and load `state["model"]`. The paired evaluator uses each model’s complete best checkpoint.
