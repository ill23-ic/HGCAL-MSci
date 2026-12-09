#!/usr/bin/env python3
"""Run the learned coordinates clue workflow from any working directory."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "workflows")]
from learned_coordinates_clue.train_and_cluster import main

if __name__ == "__main__":
    main()
