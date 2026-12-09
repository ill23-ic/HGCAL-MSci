#!/usr/bin/env python3
"""Command launcher for the HGCAL encoder benchmark; no installation required."""

import argparse
import runpy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMANDS = {
    "train-pair": (
        "src/benchmark.py",
        "Train and evaluate the matched Transformer/EdgeConv pair",
    ),
    "experiments": (
        "src/next_experiments.py",
        "Controlled training, resume and frozen readout",
    ),
    "uncapped-pair": (
        "src/uncapped100.py",
        "Uncapped memory pilot and paired training",
    ),
    "continuation-study": (
        "src/transformer_study.py",
        "Pinned-source Transformer continuation study",
    ),
    "pure-clue": (
        "src/run_pure_clue.py",
        "Frozen uncapped pure CLUE and common-readout controls",
    ),
    "max-geo-clue": (
        "src/run_max_geo_clue.py",
        "Matched or recipe-style Max model training and export",
    ),
    "spatial-clue": (
        "src/run_spatial_clue.py",
        "SpatialTransformer training and export",
    ),
    "eta-phi-clue": (
        "src/run_eta_phi_clue.py",
        "Benchmark Transformer with eta/phi inputs: training and export",
    ),
    "uncapped-sweep": (
        "src/uncapped_transformer_sweep.py",
        "Plan the uncapped Transformer epoch, dimension and depth sweep",
    ),
    "jobs": (
        "src/experiment_job_specs.py",
        "Generate or execute one experiment specification",
    ),
    "profile": (
        "src/profile_training_resources.py",
        "Measure resource use for a training specification",
    ),
    "comparison-index": (
        "src/comparison_export_index.py",
        "Validate completed four-family comparison exports",
    ),
    "continuation-summary": (
        "src/summarize_transformer_study.py",
        "Summarise continuation results",
    ),
    "timing": ("src/compare_timing.py", "Inference and recorded training timing"),
    "diagnostics": ("src/latent_diagnostics.py", "Frozen latent-space diagnostics"),
    "clue-p0": (
        "src/clue_p0_pilot.py",
        "CLUE P0 reference parity and mechanism pilot over archived exports",
    ),
    "clue-p1": (
        "src/clue_p1_tune.py",
        "CLUE P1 readout optimisation: stage-A/B tuning, merge and reporting",
    ),
    "clue-p2": (
        "src/clue_p2_finetune.py",
        "CLUE P2 fine-tuning arms, readout retune and arm comparison",
    ),
    "eval-outputs": (
        "src/eval_outputs.py",
        "Multiplicity-stratified metrics and plots from exported shards",
    ),
    "eval-compare": (
        "src/compare_eval_outputs.py",
        "Overlay eval-outputs metrics from several runs on shared plots",
    ),
    "plot": ("src/plot_comparison.py", "Plot a saved comparison"),
    "release": (
        "tools/build_source_release.py",
        "Build a source-only deployment archive",
    ),
}
COMMAND_GROUPS = {
    "Train or cluster": (
        "train-pair",
        "experiments",
        "uncapped-pair",
        "continuation-study",
        "pure-clue",
        "max-geo-clue",
        "spatial-clue",
        "eta-phi-clue",
        "clue-p2",
    ),
    "Plan and profile jobs": ("uncapped-sweep", "jobs", "profile"),
    "Inspect results": (
        "comparison-index",
        "continuation-summary",
        "timing",
        "diagnostics",
        "clue-p0",
        "clue-p1",
        "eval-outputs",
        "eval-compare",
        "plot",
    ),
    "Package source": ("release",),
}
ALIASES = {
    "benchmark": "train-pair",
    "tonight": "uncapped-sweep",
    "study": "continuation-study",
    "study-summary": "continuation-summary",
    "uncapped": "uncapped-pair",
    "v3-index": "comparison-index",
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n\n".join(
            heading
            + "\n"
            + "\n".join(f"  {name:23} {COMMANDS[name][1]}" for name in names)
            for heading, names in COMMAND_GROUPS.items()
        )
        + "\n\nVerify the code\n  test                    Run CPU regression tests"
        + "\n\nUse COMMAND --help for its options."
        + "\n\nEarlier command names remain aliases:\n"
        + "\n".join(f"  {old} -> {new}" for old, new in ALIASES.items()),
    )
    parser.add_argument(
        "command", metavar="COMMAND", choices=[*COMMANDS, "test", *ALIASES]
    )
    args = parser.parse_args(argv[:1])
    args.command = ALIASES.get(args.command, args.command)
    # Keep the archived standalone modules and their source hashes unchanged.
    sys.path.insert(0, str(ROOT / "src"))
    if args.command == "test":
        unittest.main(
            module=None,
            argv=[
                str(ROOT / "run.py"),
                "discover",
                "-s",
                str(ROOT / "tests"),
                *argv[1:],
            ],
        )
    else:
        script = ROOT / COMMANDS[args.command][0]
        sys.argv = [str(script), *argv[1:]]
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
