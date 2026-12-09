"""Load the pinned checkout and bridge removed ppbin/block_size API arguments."""

import subprocess
import sys
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

PIN = "e4eeb293a71e35a403884183c32b0d2e194581d4"


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def load(path):
    """Require unmodified tracked source at PIN; return upstream pipeline module."""
    path = Path(path).resolve()
    if git(path, "rev-parse", "HEAD") != PIN or git(
        path, "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError(f"CaloEmbed must be a clean checkout at {PIN}")
    sys.path.insert(0, str(path))
    import caloembed

    if Path(caloembed.__file__).resolve().parent.parent != path:
        raise ValueError("Another CaloEmbed checkout was already imported")
    from caloembed.scripts import run_pipeline

    return run_pipeline


@contextmanager
def compatible_clue():
    """Scope an in-memory facade to Max's wrapper. Upstream files stay untouched.

    CLUEstering 2.14.0 removed ppbin and block_size. dc/rhoc/do/dm, kernel, metric, energies,
    backend and label propagation are still executed by the installed package.
    Reject other versions rather than guessing about their semantics.
    """
    import caloembed.clustering.clue as wrapper
    import CLUEstering

    if version("CLUEstering") != "2.14.0":
        raise ValueError("This adapter is validated only with CLUEstering==2.14.0")
    original = wrapper.clue

    class Clusterer(CLUEstering.clusterer):
        def __init__(self, dc, rhoc, do=None, dm=None, ppbin=128):
            super().__init__(dc, rhoc, do, dm)

        def run_clue(self, backend=None, block_size=1024, device_id=0):
            return super().run_clue(backend=backend, device_id=device_id)

    wrapper.clue = SimpleNamespace(clusterer=Clusterer, backends=CLUEstering.backends)
    try:
        yield
    finally:
        wrapper.clue = original
