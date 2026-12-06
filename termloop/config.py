from pathlib import Path

APP_NAME = "TermLoop"
TAGLINE = "Windows terminal guitar recorder / looper  -  personal use"
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "termloop_config.json"
OUT_DIR = ROOT / "recordings"
STEPS_MS = [1, 10, 100, 1000]
MAX_UNDO = 50
