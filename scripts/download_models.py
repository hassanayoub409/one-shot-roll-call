"""Downloads the pretrained FaceNet weights and the YuNet face detector into models/ (checksums verified).

  python scripts/download_models.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rollcall.models import FILES, ensure_models  # noqa: E402


def show(fraction, name):
    print(f"\r{name}: {fraction:6.1%}", end="", flush=True)


if __name__ == "__main__":
    ensure_models(show)
    print()
    for path, _, _ in FILES:
        print(f"OK  {path.relative_to(path.parent.parent)}  ({path.stat().st_size / 1e6:.1f} MB)")
