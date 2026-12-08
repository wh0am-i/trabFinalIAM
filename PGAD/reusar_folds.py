"""Seed a refinement with prediction checkpoints from an identical fit protocol."""

import argparse
import json
import re
from shutil import copytree

from filelock import FileLock

from pgad.config import load
from pgad.data import HOME
from pgad.experiment import environment

# These settings change orchestration or fully specified recipe fields only.
SEARCH_FIELDS = {
    "candidates", "models", "views", "temporal_models", "methods", "ratios",
    "teachers", "windows", "trials", "epochs", "trees", "seconds", "seeds",
    "benchmark_reps",
}


def reuse(task, source, destination, config_path):
    src = HOME / "runs" / source / task
    dest = HOME / "runs" / destination / task
    if not (src / "leaderboard.json").is_file():
        raise ValueError("Finalize a rodada de origem antes de refinar")
    cfg = load("unrestricted", json.loads(config_path.read_text()))
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(str(dest / "writer.lock"), timeout=0):
        environment(dest, task, cfg)
        manifests = [json.loads((p / "manifest.json").read_text()) for p in (src, dest)]
        for manifest in manifests:
            for field in SEARCH_FIELDS:
                manifest["config"].pop(field, None)
        if manifests[0] != manifests[1]:
            raise ValueError("Ajuste, partições, estresse ou ambiente incompatíveis")
        checkpoint_dir = dest / "folds"
        if checkpoint_dir.exists():
            raise FileExistsError(checkpoint_dir)
        copytree(src / "folds", checkpoint_dir)
        print(f"{task}: {len(list(checkpoint_dir.glob('*/*.npz')))} checkpoints disponíveis.")
        print("A rodada avalia novas propostas e só reaproveita a mesma receita e seed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=["occupancy", "ccpp"])
    p.add_argument("--from-run", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--config", required=True)
    args = p.parse_args()
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in [args.from_run, args.run]):
        p.error("ID de execução inválido")
    reuse(args.task, args.from_run, args.run, HOME / args.config)
