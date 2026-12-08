"""Measure one deployment bundle in a fresh CPU process."""

import json
import pickle
import sys
from pathlib import Path

import psutil
import torch

from .evaluate import benchmark


def main():
    model_path = Path(sys.argv[1])
    torch.set_num_threads(1)
    sample, window, reps = pickle.load(sys.stdin.buffer)
    process = psutil.Process()
    before = process.memory_info().rss
    with model_path.open("rb") as inp:
        model = pickle.load(inp)
    result = benchmark(model, sample, window, reps)
    result.update(
        model_bytes=model_path.stat().st_size,
        rss_before_load_bytes=before,
        rss_load_and_inference_delta_bytes=max(0, result["rss_peak_bytes"] - before),
    )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
