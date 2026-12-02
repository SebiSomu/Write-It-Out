"""Where data and checkpoints live. Override with environment variables."""
import os
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = ML_DIR.parent
DATASETS_DIR = Path(os.environ.get("WIO_DATASETS", REPO_DIR / "backend" / "datasets"))
CHECKPOINTS_DIR = Path(os.environ.get("WIO_CHECKPOINTS", ML_DIR / "checkpoints"))
