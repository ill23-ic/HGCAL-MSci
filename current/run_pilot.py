#!/usr/bin/env python3
"""Run from HGCAL-MSci; never imports the supplied CLUEEEE or CaloEmbed code."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "current/hgcal_lab"))
from pilot.run import main

if __name__ == "__main__":
    main()
