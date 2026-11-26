"""Freeze a small source-only release; never connects to HPC or submits jobs."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile

from io_utils import sha256, write_json

HERE = Path(__file__).resolve().parent
FILES = '''next_experiments.py next_experiment_jobs.py clue_readout.py
advanced_experiments.py test_advanced_experiments.py NEXT_PRIORITY.md
embedding_objectives.py test_embedding_objectives.py RUN_IMPLEMENTATION_AUDIT.md
profile_next_run.py COMPLETE_RUNS.md
run_next_experiment.pbs submit_next_experiment.sh NEXT_EXPERIMENTS.md
test_next_experiments.py build_next_experiments_upload.py
benchmark.py train.py data.py models.py evaluate.py metrics.py io_utils.py
latent_diagnostics.py run_latent_diagnostics.pbs
transformer_study.py transformer_study_plan.json summarize_transformer_study.py
inspect_transformer_study.sh run_transformer_study.pbs submit_transformer_study.sh
TRANSFORMER_STUDY.md setup_cx3.sh
test_benchmark.py test_geometry.py test_latent_diagnostics.py test_transformer_study.py
test_timing.py compare_timing.py test_uncapped.py uncapped100.py
submit_uncapped100.sh run_uncapped100.pbs'''.split()


def build(output):
    output.mkdir(parents=True, exist_ok=False)
    code = output / 'code'
    code.mkdir()
    hashes = {name: sha256(HERE / name) for name in FILES}
    identity = hashlib.sha256(''.join(f'{name}:{hashes[name]}\n' for name in sorted(hashes)).encode()).hexdigest()[:12]
    release = f'next-experiments-20261125-{identity}'
    for name in FILES:
        shutil.copy2(HERE / name, code / name)
        assert sha256(code / name) == hashes[name]
    (code / 'SHA256SUMS').write_text(''.join(f'{hashes[name]}  {name}\n' for name in sorted(hashes)))
    archive = output / f'{release}.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for path in sorted(code.iterdir()):
            tar.add(path, arcname=path.name, recursive=False)
    digest = sha256(archive)
    (output / 'ARCHIVE_SHA256SUMS').write_text(f'{digest}  {archive.name}\n')
    base = '/rds/general/user/ill23/home/HGCAL/experiment_code'
    remote = f'{base}/{release}'
    helper = output / 'upload_next_experiments.sh'
    helper.write_text(f'''#!/bin/bash
# Upload a verified source-only release into a NEW directory; no jobs are run.
set -euo pipefail
cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")"
if (( $# != 1 )); then
    echo 'Usage: bash upload_next_experiments.sh ill23@YOUR_WORKING_LOGIN_HOST' >&2
    exit 2
fi
destination="$1"
[[ "$destination" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$ ]] || {{ echo 'Invalid SSH destination' >&2; exit 2; }}
shasum -a 256 -c ARCHIVE_SHA256SUMS
ssh "$destination" "mkdir -p '{base}' && mkdir '{remote}'"
scp '{archive.name}' "$destination:{remote}/package.tar.gz"
ssh "$destination" "cd '{remote}' && echo '{digest}  package.tar.gz' | sha256sum -c - && tar -xzf package.tar.gz && sha256sum -c SHA256SUMS"
printf '\\nUploaded verified code to:\\n{remote}\\nRead COMPLETE_RUNS.md and RUN_IMPLEMENTATION_AUDIT.md first.\\n'
''')
    helper.chmod(0o755)
    shutil.copy2(code / 'COMPLETE_RUNS.md', output / 'README.md')
    write_json(output / 'release.json', {'release': release, 'remote_directory': remote,
        'archive': archive.name, 'archive_sha256': digest, 'sources': hashes,
        'scope': 'source-only snapshot; no upload, submission or HPC verification performed'})
    print(f'{archive}\n{helper}\nRemote directory: {remote}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    build(parser.parse_args().output.resolve())
