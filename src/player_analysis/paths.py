"""Where models, sample data and third-party data live.

Defaults are folders in the repository root; override with the environment
variables PLAYER_ANALYSIS_MODELS and PLAYER_ANALYSIS_DATA.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODELS = Path(os.environ.get("PLAYER_ANALYSIS_MODELS", REPO / "models"))
DATA = Path(os.environ.get("PLAYER_ANALYSIS_DATA", REPO / "data"))

PLAYER_MODEL = MODELS / "football-player-detection.pt"
PITCH_MODEL = MODELS / "football-pitch-detection.pt"
BALL_MODEL = MODELS / "football-ball-detection.pt"
PERSON_MODEL = MODELS / "yolo11x.pt"  # general detector; downloaded on first use
METRICA = DATA / "metrica" / "data"


def require(path: Path) -> str:
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run scripts/setup.sh first.")
    return str(path)
