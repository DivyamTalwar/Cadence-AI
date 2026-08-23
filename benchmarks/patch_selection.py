"""Microbenchmark for Cadence device-native patch selection."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.patch_sampling import select_modal_patches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    candidates = torch.randint(
        0,
        32_000,
        (args.batch, args.samples, args.patch_size),
        device=args.device,
    )
    for _ in range(10):
        select_modal_patches(candidates, n_initial=2)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.steps):
        select_modal_patches(candidates, n_initial=2)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(f"device={args.device} batches/s={args.steps / elapsed:.2f} elapsed={elapsed:.4f}s")


if __name__ == "__main__":
    main()
