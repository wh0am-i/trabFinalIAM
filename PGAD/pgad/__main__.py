import argparse
import json
import re

from filelock import FileLock
from threadpoolctl import threadpool_limits

from .config import load
from .data import HOME
from .experiment import confirm, environment, final, search
from .report import report


def main():
    p = argparse.ArgumentParser(description="Laboratório PGAD")
    p.add_argument(
        "command",
        choices=["search", "confirm", "report", "final", "develop", "references"],
    )
    p.add_argument(
        "--profile",
        choices=["smoke", "standard", "extreme", "unrestricted"],
        default="smoke",
    )
    p.add_argument("--task", choices=["occupancy", "ccpp", "both"], default="both")
    p.add_argument("--run", required=True)
    p.add_argument("--config", type=str, help="JSON overrides relative to PGAD")
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run):
        p.error("Use letters, digits, _ or - for run name")
    overrides = json.loads((HOME / args.config).read_text()) if args.config else {}
    cfg = load(args.profile, overrides)
    tasks = ("occupancy", "ccpp") if args.task == "both" else [args.task]
    for task in tasks:
        run = HOME / "runs" / args.run / task
        run.mkdir(parents=True, exist_ok=True)
        with (
            FileLock(str(run / "writer.lock"), timeout=0),
            threadpool_limits(limits=cfg["workers"]),
        ):
            frame = environment(run, task, cfg)
            if args.command in {"search", "develop"}:
                if not search(run, task, frame, cfg):
                    print("Time budget reached. Re-run this command to resume.")
                    return
            if args.command in {"confirm", "develop"}:
                confirm(run, task, frame, cfg)
            if args.command == "references":
                from .references import references

                references(run, task, frame, cfg)
            if args.command == "final":
                final(run, task, cfg)
            if args.command in {"report", "develop", "final"}:
                report(run, task, frame, cfg)
            print(f"{task} {args.command}: {run.relative_to(HOME)}", flush=True)


if __name__ == "__main__":
    main()
