"""Build a new, validation-only comparison from one or more completed searches."""

import argparse
import json
import re

from pgad.data import HOME
from pgad.io import save_json


def proposals(task, sources, top):
    config = None
    protocol = None
    recipes = {}
    for source in sources:
        base = HOME / "runs" / source / task
        manifest = json.loads((base / "manifest.json").read_text())
        signature = (manifest["partition"], manifest["folds"])
        if protocol is not None and protocol != signature:
            raise ValueError("Source runs have different folds or development rows")
        protocol = signature
        config = manifest["config"].copy()
        rows = json.loads((base / "leaderboard.json").read_text())
        chosen = [r["family"] for r in rows if r["eligible"]][:top]
        chosen.extend(
            r["family"] for r in rows if r["family"] in {"linear", "ensemble", "pgad"}
        )
        for family in chosen:
            record = json.loads(
                (base / "confirmation" / (family + ".json")).read_text()
            )
            s = record["variants"][record["selected"]]["spec"].copy()
            del s["model"]
            existing = recipes.setdefault(family, [])
            if s not in existing:
                existing.append(s)
    if not recipes:
        raise ValueError("No candidates available")
    config.pop("gap")
    config.update(
        candidates=recipes,
        models=sorted({f.removesuffix("-temporal") for f in recipes}),
        temporal_models=sorted(
            f.removesuffix("-temporal") for f in recipes if f.endswith("-temporal")
        ),
        seeds=[42, 137, 913],
    )
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["ccpp", "occupancy"], required=True)
    p.add_argument("--from-runs", nargs="+", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--top", type=int, default=3)
    p.add_argument("--trials", type=int, default=12)
    a = p.parse_args()
    if (
        any(not re.fullmatch(r"[A-Za-z0-9_-]+", v) for v in [a.name, *a.from_runs])
        or a.top < 1
    ):
        p.error("Invalid name or top")
    cfg = proposals(a.task, a.from_runs, a.top)
    if a.trials < 2 + max(map(len, cfg["candidates"].values())):
        p.error("Budget insufficient for controls and inherited proposals")
    cfg["trials"] = a.trials
    out = HOME / "config" / (a.name + ".json")
    if out.exists() and cfg != json.loads(out.read_text()):
        raise FileExistsError("Choose a new refinement name")
    save_json(out, cfg)
    print(out.relative_to(HOME))


if __name__ == "__main__":
    main()
