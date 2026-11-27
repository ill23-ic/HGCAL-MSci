# Source-only deployment

Run from the benchmark root using an existing environment. Build into a new
directory outside this source tree:

```bash
python run.py release --output /ABSOLUTE/NEW_DELIVERY
```

The builder creates `code/`, a checksummed archive, `release.json`, an archive
checksum file and `upload_next_experiments.sh`. Source, configuration, tests,
scripts and documentation retain their directory structure. Datasets, environments,
checkpoints, generated results and caches are excluded. Existing deliveries are refused.

Before transferring, inspect the manifest and run the packaged CPU tests:

```bash
cd /ABSOLUTE/NEW_DELIVERY/code
python run.py test -v
```

The upload helper requires the user's working SSH destination and creates a new
release directory under `HGCAL/experiment_code/`; it refuses an existing destination.
It verifies archive and source checksums. It does not submit training jobs.
Use it only when remote upload is explicitly authorised for that session.

After an authorised transfer, set `CODE` to the exact printed release directory.
From that directory, reuse the existing HPC interpreter and check imports without
installing anything:

```bash
cd "$CODE"
export HGCAL_PYTHON=/rds/general/user/ill23/home/HGCAL/HGCAL-MSci/local/venv/bin/python
source ./scripts/hpc/setup_cx3.sh
load_benchmark_environment check
sha256sum -c SHA256SUMS
"$benchmark_python" run.py test -v
```

For a reviewed absolute job JSON, inspect its command before explicitly submitting:

```bash
bash scripts/hpc/submit_next_experiment.sh /ABSOLUTE/JOB.json
# Only after review and authorisation:
bash scripts/hpc/submit_next_experiment.sh /ABSOLUTE/JOB.json --submit
```

These paths apply to the new structured release. Do not copy individual files over
the existing flat HPC benchmark or move its results/data/environments. The historical
Transformer study defaults to `results/<registered-run>` under the code root; when
using a new release, pass the original absolute `--source-run` or set
`HGCAL_STUDY_SOURCE` for its PBS helpers. No remote action was part of this cleanup.
