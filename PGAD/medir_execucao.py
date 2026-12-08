"""Run a PGAD command with wall time and sampled NVIDIA memory telemetry."""

import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from pgad.io import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("pgad_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    directory = root / "validation"
    start = time.monotonic()
    started = datetime.now().astimezone().isoformat()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLCONFIGDIR=str(root / ".mpl"))
    command = [sys.executable, "-u", "-m", "pgad", *args.pgad_args]
    with (directory / (args.label + ".log")).open("w", buffering=1) as log:
        with (directory / (args.label + "-gpu.csv")).open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["elapsed_s", "device_mib", "pipeline_mib", "util_pct", "temp_c"])
            with subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=log) as process:
                peak_device = peak_pipeline = 0
                while process.poll() is None:
                    total, util, temp = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,temperature.gpu",
                         "--format=csv,noheader,nounits", "-i", "0"], text=True,
                    ).strip().split(",")
                    gpu_processes = subprocess.check_output(
                        ["nvidia-smi", "--query-compute-apps=pid,used_memory",
                         "--format=csv,noheader,nounits", "-i", "0"], text=True,
                    )
                    memory = 0
                    for pid, value in csv.reader(gpu_processes.splitlines()):
                        if int(pid) == process.pid:
                            memory = int(value)
                    peak_device = max(peak_device, int(total))
                    peak_pipeline = max(peak_pipeline, memory)
                    writer.writerow([round(time.monotonic() - start, 2), total.strip(),
                                     memory, util.strip(), temp.strip()])
                    out.flush()
                    time.sleep(2)
    save_json(directory / (args.label + "-execution.json"), {
        "started": started, "wall_seconds": time.monotonic() - start,
        "command_args": args.pgad_args, "exit_code": process.returncode,
        "peak_device_mib_sampled": peak_device, "peak_pipeline_mib_sampled": peak_pipeline,
    })
    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
