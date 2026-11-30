#!/usr/bin/env python3
"""Run the pinned external CaloEmbed raw baseline with frozen input identities."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "current/hgcal_lab"))
from baseline.runner import main

if __name__ == "__main__":
    main()
