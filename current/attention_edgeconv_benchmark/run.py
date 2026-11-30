#!/usr/bin/env python3
"""Command launcher for the HGCAL encoder benchmark; no installation required."""
import argparse
from pathlib import Path
import runpy
import sys
import unittest

ROOT = Path(__file__).resolve().parent
COMMANDS = {
    "pure-clue": ("src/run_pure_clue.py", "Frozen uncapped pure CLUE and common-readout controls"),
    "max-geo-clue": ("src/run_max_geo_clue.py", "Matched or recipe-style Max model training and V3 export"),
    "v3-index": ("src/v3_index.py", "Validate completed four-family comparison payloads"),
    "benchmark": ("src/benchmark.py", "Original paired training and checkpoint evaluation"),
    "experiments": ("src/next_experiments.py", "Controlled training, resume and frozen readout"),
    "jobs": ("src/next_experiment_jobs.py", "Generate or execute one experiment specification"),
    "profile": ("src/profile_next_run.py", "Bounded resource pilot in an authorised allocation"),
    "tonight": ("src/tonight_runs.py", "Ranked uncapped epoch/dimension/depth study with bounded job lanes"),
    "study": ("src/transformer_study.py", "Pinned-source Transformer continuation study"),
    "study-summary": ("src/summarize_transformer_study.py", "Summarise continuation results"),
    "uncapped": ("src/uncapped100.py", "Uncapped memory pilot and paired training"),
    "timing": ("src/compare_timing.py", "Inference and recorded training timing"),
    "diagnostics": ("src/latent_diagnostics.py", "Frozen latent-space diagnostics"),
    "plot": ("src/plot_comparison.py", "Plot a saved comparison"),
    "release": ("tools/build_next_experiments_upload.py", "Build a source-only deployment archive"),
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Commands:\n" + "\n".join(
            f"  {name:15} {description}" for name, (_, description) in COMMANDS.items())
        + "\n  test            Run CPU regression tests\n\nUse COMMAND --help for its options.")
    parser.add_argument("command", choices=[*COMMANDS, "test"])
    args = parser.parse_args(argv[:1])
    # Keep the archived standalone modules and their source hashes unchanged.
    sys.path.insert(0, str(ROOT / "src"))
    if args.command == "test":
        unittest.main(module=None, argv=[str(ROOT / "run.py"), "discover",
                                        "-s", str(ROOT / "tests"), *argv[1:]])
    else:
        script = ROOT / COMMANDS[args.command][0]
        sys.argv = [str(script), *argv[1:]]
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
