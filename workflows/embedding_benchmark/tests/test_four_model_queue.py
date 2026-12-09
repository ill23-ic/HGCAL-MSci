"""Exercise the generated pilot without accessing PBS or detector data."""

import hashlib
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/hpc"
LAUNCHERS = ("queue_four_models.sh", "queue_four_models_with_clue.sh")


class FourModelQueueTests(unittest.TestCase):
    def test_pilot_imports_archived_or_current_module(self):
        for launcher in LAUNCHERS:
            code = re.search(
                r"<<'PY'\n(.*?)\nPY", (SCRIPTS / launcher).read_text(), re.S
            )[1]
            for module in ("four_model_runs", "clue_comparison_runs"):
                with (
                    self.subTest(launcher=launcher, module=module),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    root = Path(directory)
                    (root / "src").mkdir()
                    (root / "src" / f"{module}.py").write_text(
                        "import numpy as np\n"
                        "def native_clue(points, weights, parameters):\n"
                        "    return np.array([0, 0, 0, 1, 1, 1])\n"
                    )
                    result = subprocess.run(
                        [sys.executable, "-I", "-B", "-c", code],
                        cwd=root,
                        capture_output=True,
                        text=True,
                        timeout=45,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    for metric in ("euclidean", "weighted_chebyshev"):
                        self.assertIn(
                            f"Native CLUE smoke passed: {metric}", result.stdout
                        )

    def test_missing_module_fails_before_output_or_submission(self):
        for launcher in LAUNCHERS:
            with (
                self.subTest(launcher=launcher),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                stamp = b"test release\n"
                (root / "stamp").write_bytes(stamp)
                (root / "SHA256SUMS").write_text(
                    f"{hashlib.sha256(stamp).hexdigest()}  stamp\n"
                )
                qsub = root / "qsub"
                qsub.write_text('#!/bin/bash\ntouch "$HGCAL_FOUR_CODE/submitted"\n')
                qsub.chmod(0o755)
                env = dict(
                    os.environ,
                    HGCAL_FOUR_CODE=str(root),
                    HGCAL_FOUR_OUT=str(root / "out"),
                    HGCAL_PYTHON=sys.executable,
                    HGCAL_QSUB=str(qsub),
                )
                result = subprocess.run(
                    ["/bin/bash", str(SCRIPTS / launcher), "--submit"],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("Missing four-model benchmark module", result.stderr)
                self.assertFalse((root / "out").exists())
                self.assertFalse((root / "submitted").exists())
