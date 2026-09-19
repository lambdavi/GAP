import sys
from pathlib import Path


def ensure_maniskill_on_path() -> Path:
    """Add maniskill/ to sys.path so vision modules can be imported."""
    maniskill_root = Path(__file__).resolve().parents[1] / "maniskill"
    maniskill_str = str(maniskill_root)
    if maniskill_str not in sys.path:
        sys.path.insert(0, maniskill_str)
    return maniskill_root
