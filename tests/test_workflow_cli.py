"""Exercise workflow routing without datasets, training, installs or PBS access."""

import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class WorkflowCliTests(unittest.TestCase):
    def invoke(self, *args, cwd=None):
        result = subprocess.run(
            [sys.executable, str(ROOT / "run.py"), *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=45,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_root_menu_needs_no_workflow_imports(self):
        # -S excludes third-party site packages: selecting a workflow remains optional.
        result = subprocess.run(
            [sys.executable, "-S", str(ROOT / "run.py"), "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in (
            "embedding",
            "raw-clue",
            "learned-clue",
            "grouping-lab",
            "original-reproduction",
        ):
            self.assertIn(name, result.stdout)

    def test_embedding_options_and_old_alias_forward_identically(self):
        canonical = self.invoke("embedding", "train-pair", "--help")
        self.assertIn("{run,evaluate}", canonical)
        self.assertEqual(canonical, self.invoke("embedding", "benchmark", "--help"))

    def test_learned_coordinates_entry_imports_from_another_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.invoke("learned-clue", "--help", cwd=directory)
            self.assertIn("prepare,train", output)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_shared_lab_entry_imports_sibling_evaluator(self):
        output = self.invoke("grouping-lab", "--help")
        self.assertIn("--routes", output)

    def test_original_wrapper_still_uses_repository_runtime_root(self):
        namespace = runpy.run_path(str(ROOT / "archive/clueeee_reproduction/train.py"))
        self.assertEqual(namespace["ROOT"], ROOT)
        self.assertIn("--cache-dir", self.invoke("original-reproduction", "--help"))


if __name__ == "__main__":
    unittest.main()
