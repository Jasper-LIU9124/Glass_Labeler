"""Quick check: Torch + CUDA + SAM(sam3.pt) load."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import SAM


def main() -> None:
    p = argparse.ArgumentParser(description="Verify torch/CUDA and load SAM checkpoint.")
    p.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "weights" / "sam3.pt",
    )
    args = p.parse_args()
    mp = args.model.resolve()
    if not mp.is_file():
        raise SystemExit(f"Checkpoint not found: {mp}")
    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    m = SAM(str(mp))
    print("Model loaded:", type(m))


if __name__ == "__main__":
    main()
