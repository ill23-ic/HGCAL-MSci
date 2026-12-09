import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "workflows")]
from raw_clue_baseline.caloembed_adapter import load

load(os.environ.get("CALOEMBED_DIR", ROOT.parent / "external/CaloEmbed"))
