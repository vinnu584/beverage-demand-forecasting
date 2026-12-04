"""Regenerate the synthetic dataset in data/synthetic/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from demand.synthetic import make_dataset  # noqa: E402

if __name__ == "__main__":
    for name, path in make_dataset(Path("data/synthetic")).items():
        print(f"{name:<11} -> {path}")
