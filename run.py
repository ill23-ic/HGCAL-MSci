#!/usr/bin/env python3
"""Choose an HGCAL workflow by what it does; no installation is required."""

import argparse
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKFLOWS = {
    "embedding": (
        "workflows/embedding_benchmark/run.py",
        "Train/compare encoders and cluster their embeddings",
    ),
    "raw-clue": (
        "workflows/raw_clue_baseline/__main__.py",
        "Run pinned CaloEmbed CLUE on raw HDF5 coordinates",
    ),
    "learned-clue": (
        "workflows/learned_coordinates_clue/__main__.py",
        "Train local attention coordinates, then apply hard CLUE",
    ),
    "grouping-lab": (
        "archive/grouping_lab/hgcal_lab/run_rcs.py",
        "Run the earlier independent grouping framework",
    ),
    "original-reproduction": (
        "archive/clueeee_reproduction/train.py",
        "Run the original supplied CLUEEEE wrapper",
    ),
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Workflows:\n"
        + "\n".join(
            f"  {name:24} {description}" for name, (_, description) in WORKFLOWS.items()
        )
        + "\n\nUse WORKFLOW --help for its options. Relative paths use your current directory.",
    )
    parser.add_argument("workflow", choices=WORKFLOWS, nargs="?")
    args = parser.parse_args(argv[:1])
    if args.workflow is None:
        parser.print_help()
        return
    script = ROOT / WORKFLOWS[args.workflow][0]
    sys.path[:0] = [str(script.parent), str(ROOT), str(ROOT / "workflows")]
    if args.workflow == "grouping-lab":
        sys.path[:0] = [
            str(ROOT / "archive/grouping_lab/hgcal_lab"),
            str(ROOT / "archive/grouping_lab/hgcal_eval"),
        ]
    sys.argv = [str(script), *argv[1:]]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
