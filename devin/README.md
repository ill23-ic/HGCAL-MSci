> Relocated on 27 November 2026. This is the inherited workflow documentation.
> Commands below retain their historical paths; use the [repository guide](../README.md)
> for the reorganised checkout. Existing environments and local outputs stay at repository-root `local/`.

# First CLUEEEE baseline on Imperial RCS

**8 November hard-CLUE pilot:** [pilot/README.md](pilot/README.md) provides the
separate LC → geometry-aware Transformer → unnormalised R³ → established hard
CLUEstering runner, dataset audit, frozen split and PBS commands. It does not invoke
the original training route below. See [pilot/REPORT.md](pilot/REPORT.md) for the
measured local smoke outcome and remaining HPC/physics limits.

This folder runs the supplied transformer and differentiable CLUE without changing
either model module. Original CLUEEEE files and data remain untouched. Nothing in
`local/` is intended for GitHub. No remote submission is performed automatically.

## What is here

- `train.py`: terminal runner, logging, checks, validation figures and exports.
- `submit.pbs`: one-GPU Imperial RCS job; no hard-coded CERN paths.
- `setup_rcs.sh`: guarded RCS-only environment setup; refuses to run on the Mac.
- `rcs_organise.py`: preview, apply and undo conservative UROP organisation.
- `local/original/`: exact source notebook/modules, config, splits and SHA-256 record.
- `local/working/`: identical copies of the two Python modules used by the runner.
- `local/cache/`, `local/runs/`: generated files, excluded from Git.

The default data location is the sibling `../CLUEEEE/closeby_layer_clusters/`.
Override it with `--data-dir` locally, or `HGCAL_DATA_DIR` in PBS.
Paths do not depend on the directory from which Python is launched.

Python 3.10+ with PyTorch 2.x, NumPy, matplotlib and scikit-learn is required.
Jupyter, PyG, ROOT and native CLUEstering are not needed. Use a CUDA-compatible
PyTorch environment on RCS. Your SSH output confirmed `PyTorch/2.1.2-foss-2023a-CUDA-12.1.1` and
Python 3.11.3. The PBS script now loads that module and uses this project's own
`local/venv/bin/python`; your UROP Conda environments are not activated.

## Local check (CPU, explicit)

From this folder, using a Python environment containing the required packages:

```bash
python train.py --mode smoke --device cpu
```

Smoke mode uses the first saved training/validation file from each sample,
two training events and one validation event per sample, 64 nodes/event and
two epochs. The real network architecture and joint objective are retained.
It checks all four multiplicities, backward gradients, probabilities, checkpoint
reload and plotting. Its scores are a technical check, not research results.

The default device is **CUDA**, so a PBS run fails clearly if a GPU is absent.
Run `python train.py --help` for the small set of path and epoch options.

## 1. Transfer code and the same data to RCS

On your laptop, connect to Imperial's network/Unified Access and replace
`ill23`. These commands transfer to your own HPC account, not GitHub.
Use your RDS project directory instead of `$HOME/HGCAL` if that is your normal
approved storage location; check your storage quota before transfer.

```bash
HPC_HOST=ill23@login.cx3.hpc.imperial.ac.uk
ssh "$HPC_HOST" 'mkdir -p "$HOME/HGCAL/CLUEEEE/closeby_layer_clusters"'

# Run these from the HGCAL folder containing CLUEEEE and HGCAL-MSci.
rsync -av --exclude='local/cache/' --exclude='local/runs/' \
  --exclude='local/verification/' --exclude='local/venv/' \
  --exclude='__pycache__/' --exclude='.DS_Store' \
  HGCAL-MSci/ "$HPC_HOST:HGCAL/HGCAL-MSci/"

rsync -av CLUEEEE/closeby_layer_clusters/ \
  "$HPC_HOST:HGCAL/CLUEEEE/closeby_layer_clusters/"
```

**Existing RCS archive:** your SSH listing already shows `~/CLUEEEE.tgz`.
If that is the supplied snapshot, the raw data need not be uploaded again.
Extract only its data subtree into the new HGCAL folder (not into your UROP folder),
refusing to overwrite an existing copy:

```bash
mkdir -p "$HOME/HGCAL"
tar -xzf "$HOME/CLUEEEE.tgz" -C "$HOME/HGCAL" --keep-old-files CLUEEEE/closeby_layer_clusters
```

Run archive extraction once; if the data already exist, inspect them instead of
rerunning this command. Prefer a short CPU batch job for extraction if it is slow
or filesystem-intensive on your login node. The organiser retains the old archive
path as a symlink if it moves the archive to `HGCAL/archives/`.

This transfers the small working/snapshot files and the raw JSONL dataset once.
It does not transfer the old NPZ cache, training checkpoints, large archive or
new laptop results. The local dataset is reused in place without duplication.

## 2. Create HGCAL's separate RCS environment

After transferring this folder, run this command **in the Mac terminal**. It
executes the setup remotely, so it cannot accidentally install the RCS environment
on the Mac after an SSH disconnect:

```bash
ssh -o ServerAliveInterval=60 -o ServerAliveCountMax=3 \
  ill23@login.cx3.hpc.imperial.ac.uk \
  'bash -l "$HOME/HGCAL/HGCAL-MSci/setup_rcs.sh"'
```

Enter your RCS password when prompted. Successful completion prints the environment
path, Python/PyTorch/CUDA/NumPy versions and a setup-passed message, then deliberately
returns to the Mac terminal. This command does not submit any jobs.

The setup script first requires Linux, username `ill23` and the confirmed RCS home
`/rds/general/user/ill23/home`. It loads the confirmed CUDA module and uses its
verified Python 3.11.3 interpreter. It stops on errors and never overwrites a
partial or symlinked virtual environment. The new environment is
`$HOME/HGCAL/HGCAL-MSci/local/venv`. It reads the shared, read-only RCS PyTorch
module, while installing missing plotting/analysis packages only into this venv.

`PYTHONNOUSERSITE=1` excludes user-wide Python packages. Neither `mumax_env` nor
`pidonet` is activated or changed. NumPy stays below 2 for compatibility with the
older binary stack; see [NumPy compatibility guidance](https://numpy.org/doc/stable/user/troubleshooting-importerror.html).
Only binary wheels are installed, so missing wheels cause a clear failure instead
of compilation on the login node. Installed package versions are saved in
`local/packages.json`. CUDA execution is tested later in an allocated GPU job.

For a later interactive SSH session, after login:

```bash
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
export PYTHONNOUSERSITE=1
source "$HOME/HGCAL/HGCAL-MSci/local/venv/bin/activate"
```

Only run those three lines when your prompt is on RCS (`[ill23@login-... ]`).
If SSH disconnects and the prompt shows your Mac name, reconnect before issuing
remote commands. Do not copy the accidental Mac venv to RCS or modify UROP envs.

## 3. Submit a smoke test, then the trial

After transferring our small working folder and preparing the data, submit from
`$HOME/HGCAL/HGCAL-MSci`:

```bash
cd "$HOME/HGCAL/HGCAL-MSci"
qsub -l walltime=00:15:00 -v HGCAL_MODE=smoke submit.pbs
qstat -u "$USER"
```

Wait for the smoke job to finish. Check its PBS output and
`local/runs/smoke_*/status.json`: it must report `"state": "complete"` and
`"checkpoint_reload": "passed"`. Inspect `preflight.json` (four samples)
and `event_counts.json` (8 training/4 validation events).

Then submit the five-epoch baseline:

```bash
qsub -v HGCAL_MODE=trial submit.pbs
```

The PBS script loads the confirmed CUDA module and selects this project's venv.
`HGCAL_MODULE` and `HGCAL_PYTHON` can override those choices if needed; an explicitly
empty `HGCAL_MODULE` skips module loading. `HGCAL_DATA_DIR` selects data elsewhere;
`HGCAL_EPOCHS` overrides epochs. Values passed with `qsub -v` cannot contain commas.

The request is one GPU, four CPU cores, 24 GB host RAM and two hours by default.
No specific GPU model is requested. The laptop can disconnect after successful
submission. Checkpoints stay on persistent storage each epoch. Cache preparation
is locked against simultaneous writers. There is no automatic resume workflow.

## 4. Inspect and retrieve results

Every invocation creates a fresh timestamped run directory. `--run-dir` can give
an explicit name, but an existing directory is refused, including a failed run.

Important outputs:

- `RESULTS.md`, `validation_metrics.json`, `training_curves.png`.
- `validation_examples.png` and four `example_n*_delta10.npz` prediction exports.
- `history.json`, `best.pt`, `last.pt`.
- `config.json`, `splits.json`, `used_files.json`, `event_counts.json`.
- `environment.json`, `preflight.json`, `run.log`, `status.json`, `examples.json`.

The trial uses all 8,000 training and 1,200 validation events from the exact
supplied split, with at most 256 LCs per event, seed 42 and the original model/
joint loss. The original 800-event test split is never cached or evaluated here.
Best metrics come from the checkpoint-selection validation pass in `history.json`.
Examples use that reloaded best checkpoint and deterministic validation nodes.
Group colours are local to each example panel, not matched truth/prediction IDs.

The trial runs five epochs instead of the saved run's fifteen. The unchanged
`fit()` sets cosine `T_max=epochs`, so this also shortens its learning-rate
schedule; it is not an exact five-epoch prefix of the old run. Smoke and trial
metrics should not be compared as identical experiments. No canonical-loss,
backbone or native-CLUE changes are included in this first operational baseline.

To retrieve outputs, on your laptop from the HGCAL folder:

```bash
rsync -av ill23@login.cx3.hpc.imperial.ac.uk:HGCAL/HGCAL-MSci/local/runs/ \
  HGCAL-MSci/local/runs/
```

Only `status.json` with state `complete` confirms the whole wrapper finished.
If it failed or was killed, completed-epoch checkpoints/history may still exist.
Keep them and inspect the PBS output and `run.log`; do not reuse the same run path.
Preliminary validation scores describe sampled nodes and are not full-event
reconstruction or evidence of improvement over the supplied baseline.

## Provenance and publication

`local/original/SHA256.json` records the untouched snapshot. The two working
modules should match their original hashes. Only the wrapper and PBS instructions
are new. The public `ill23-ic/HGCAL-MSci` repository is not modified by these steps.
Never upload `local/`, CLUEEEE source/notebooks/data or checkpoints to it.

References: [RCS SSH](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/getting-started/using-ssh/),
[GPU jobs](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/queues/gpu-jobs/),
[PBS jobs](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/getting-started/running-your-first-job/),
[PyTorch installation](https://pytorch.org/get-started/locally/).

## Optional: organise existing UROP work

`rcs_organise.py` is our small, reversible organiser; it does not run simulations.
Transfer it with this folder, then run on RCS:

```bash
python3 "$HOME/HGCAL/HGCAL-MSci/rcs_organise.py" plan
```

It writes a dated JSON plan under `~/UROP/organisation/` and prints the planned
paths. It does not move work files in plan mode. It recognises RF/SOT, MuMax and
PIDONet names from the supplied home listing, grouping them under
`UROP/organized/TOPIC/YYYY-MM/CATEGORY/ORIGINAL_NAME`. Month means UTC modification
month, not a claimed experiment date. Ambiguous Untitled files and requirements.txt
are left in place for content review.

Existing contents of `~/UROP/`, MuMax binaries, miniforge3, Conda environments,
configuration folders and hidden files are left in place. The clearly identified
CLUEEEE.tgz archive is planned for `~/HGCAL/archives/CLUEEEE.tgz`.

After inspecting the JSON, use its exact printed path:

```bash
python3 "$HOME/HGCAL/HGCAL-MSci/rcs_organise.py" apply /FULL/PATH/TO/plan_TIMESTAMP.json
```

Apply requires an empty `qstat -u` result, unchanged source metadata and absent
destinations. It moves whole entries on the same filesystem, preserves names,
contents and timestamps, and creates compatibility symlinks at old home paths.
Thus home still lists those links; remove them only after migrating old scripts.
The links preserve common old-path usage, but code resolving symlinks or deriving
paths from script locations should still be reviewed before rerunning old work.
A lock prevents concurrent apply/undo operations; a journal permits rollback.

To restore original locations, using the same JSON:

```bash
python3 "$HOME/HGCAL/HGCAL-MSci/rcs_organise.py" undo /FULL/PATH/TO/plan_TIMESTAMP.json
```

Undo removes only checked compatibility symlinks and moves the same original
entries back. It refuses collisions and unexpected identities. Archive duplicates
are retained; no original work is deleted. Plan mode can be used without applying.

## Raw CLUEstering baseline

The executable raw-coordinate experiment and exact commands are in
[baseline/README.md](baseline/README.md). It invokes pinned external CaloEmbed
and established CLUEstering, records input identities and saves physics metrics
plus event displays. See [baseline/REPORT.md](baseline/REPORT.md) for the
verification record and data-access status.
