"""Optional Modal deployment for the CLUE P2 fine-tuning arms (build only).

This file is never imported by src/ or tests/ and is not deployed. It defines
a debian_slim Python 3.11 image with the pinned benchmark versions
(torch 2.1.2, numpy 1.25.1, scipy 1.11.1, CLUEstering 2.14.0) plus a native
CLUE smoke in the image build step (the CLUEstering manylinux wheels need
glibc >= 2.34, so `ldd --version` is printed for the record). The
`hgcal-clue-p2` Volume is mounted at /vol with /vol/data, /vol/reference and
/vol/outputs; the remote function shells `python run.py clue-p2 --mode train`.

STORAGE POLICY: uploading the dataset (closeby_layer_clusters) or the archived
reference checkpoint to the Modal volume requires the user's explicit
approval -- data and checkpoints stay on HPC by default and CMS/Imperial data
handling rules have not been checked against an external GPU provider. No
upload and no `modal run` has been performed.
"""
import modal

app = modal.App('hgcal-clue-p2')
vol = modal.Volume.from_name('hgcal-clue-p2', create_if_missing=True)
REPO = '/repo'

NATIVE_SMOKE = r'''
import numpy as np
from clue_reference import native_labels, partitions_equal
x = np.array([[0, 0, 0], [.05, 0, 0], [.1, 0, 0],
              [5, 0, 0], [5.05, 0, 0], [5.1, 0, 0]], dtype=np.float32)
w = np.ones(6, dtype=np.float32)
y, how = native_labels(x, w, .2, .5, 1.4, .6)
assert (y >= 0).all() and y[0] != y[3] and \
    partitions_equal(y, y)['equal'], (how, y)
print('native smoke ok:', how)
'''

image = (
    modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.1.2', 'numpy==1.25.1', 'scipy==1.11.1',
                 'CLUEstering==2.14.0')
    .run_commands('ldd --version')
    .add_local_dir('.', remote_path=REPO)
    .run_commands(
        f'cd {REPO} && PYTHONPATH=src python -c "{NATIVE_SMOKE}"')
)


@app.function(image=image, gpu='L40S', timeout=6 * 60 * 60,
              volumes={'/vol': vol})
def train_arm(arm: str, forest_backend: str = 'reference',
              extra: str = '') -> None:
    """Run `clue-p2 --mode train` for one arm inside the Modal container."""
    import subprocess
    cmd = (f'cd {REPO} && python run.py clue-p2 --mode train '
           f'--arm {arm} --source-run /vol/reference --data-dir /vol/data '
           f'--output /vol/outputs/{arm} --device cuda '
           f'--forest-backend {forest_backend} --native auto '
           f'--retune-trials 64 --workers 4 --cpu-threads 4 {extra}')
    subprocess.run(cmd, shell=True, check=True)


@app.local_entrypoint()
def main(arm: str = 'A0', forest_backend: str = 'reference') -> None:
    train_arm.remote(arm, forest_backend)
