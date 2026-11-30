from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "current/hgcal_lab"), str(ROOT.parent / "current/hgcal_eval")]
from baseline.external import load

load(os.environ.get("CALOEMBED_DIR", ROOT.parent.parent / "external/CaloEmbed"))
