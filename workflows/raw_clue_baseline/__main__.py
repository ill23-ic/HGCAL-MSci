#!/usr/bin/env python3
"""Run the raw clue baseline workflow from any working directory."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "workflows")]
from raw_clue_baseline.run_raw_clue import main

if __name__ == "__main__":
    main()
