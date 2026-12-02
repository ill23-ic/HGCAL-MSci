from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "workflows"), str(ROOT / "shared/hgcal_lab"), str(ROOT / "shared/hgcal_eval")]
from raw_clue_baseline.caloembed_adapter import load

load(os.environ.get("CALOEMBED_DIR", ROOT.parent / "external/CaloEmbed"))
