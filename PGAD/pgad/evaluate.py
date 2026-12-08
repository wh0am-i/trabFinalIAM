import os
import pickle
import platform
import threading
import time

import numpy as np
import psutil
from sklearn import metrics as m
from threadpoolctl import threadpool_limits

from .data import COLS
from .features import segments


def threshold(y, p, fp, fn):
    # Evaluate every distinct operating point, including all-negative.
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(-p, kind="stable")
    pred = p[order]
    tp = np.cumsum(y[order])
    count = np.arange(1, len(p) + 1)
    ends = np.r_[pred[:-1] != pred[1:], True]
    costs = np.r_[fn * y.sum(), (fp * (count - tp) + fn * (y.sum() - tp))[ends]]
    thresholds = np.r_[np.nextafter(1.0, 2.0), pred[ends]]
    best = costs == costs.min()
    return float(
        thresholds[np.flatnonzero(best)[np.argmin(abs(thresholds[best] - 0.5))]]
    )


def score(task, y, p):
    if task == "occupancy":
        return float(m.f1_score(y, p >= 0.5, zero_division=0))
    return -float(np.sqrt(m.mean_squared_error(y, p)))


def metrics(task, y, p, cut=0.5, fp=1, fn=3):
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite predictions")
    if task == "ccpp":
        err = y - p
        return dict(
            r2=float(m.r2_score(y, p)),
            mae=float(abs(err).mean()),
            rmse=float(np.sqrt(np.mean(err**2))),
            bias=float(err.mean()),
            abs_error_p95=float(np.quantile(abs(err), 0.95)),
        )
    d = np.asarray(p, dtype=float) >= cut
    tn, fpos, fneg, tp = map(int, m.confusion_matrix(y, d, labels=[0, 1]).ravel())
    return dict(
        f1=float(m.f1_score(y, d, zero_division=0)),
        precision=float(m.precision_score(y, d, zero_division=0)),
        recall=float(m.recall_score(y, d, zero_division=0)),
        accuracy=float((d == y).mean()),
        roc_auc=float(m.roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        average_precision=float(m.average_precision_score(y, p)) if np.any(y) else None,
        pr_auc=float(m.auc(*m.precision_recall_curve(y, p)[1::-1]))
        if np.any(y)
        else None,
        tn=tn,
        fp=fpos,
        fn=fneg,
        tp=tp,
        cost_per_row=(fp * fpos + fn * fneg) / len(y),
        confusion_normalized=m.confusion_matrix(
            y, d, labels=[0, 1], normalize="true"
        ).tolist(),
    )


def detection(frame, y, p, cut):
    p = np.asarray(p, dtype=np.float64)
    dt, reset = segments(frame)
    result = {}
    for label in (0, 1):
        delays = []
        missed = 0
        for i in np.flatnonzero(
            (np.r_[False, y[:-1] != y[1:]]) & ~reset & (y == label)
        ):
            j = i
            while (
                j < len(y)
                and y[j] == label
                and (j == i or not reset[j])
                and (p[j] >= cut) != label
            ):
                j += 1
            if j < len(y) and y[j] == label and (i == j or not reset[j]):
                delays.append(float(dt[i + 1 : j + 1].sum()))
            else:
                missed += 1
        result[str(label)] = dict(
            detected=len(delays),
            missed=missed,
            median_delay_seconds=float(np.median(delays)) if delays else None,
        )
    return result


def stressed(task, val, train, seed, kind, level):
    rng = np.random.default_rng(seed)
    cols = COLS[task]
    x = val[cols].to_numpy(copy=True)
    scale = train[cols].std().to_numpy()
    shift = (
        rng.normal(size=x.shape)
        if kind == "noise"
        else np.linspace(0, 1, len(x))[:, None] * rng.choice([-1, 1], size=x.shape[1])
    )
    arr = x + level * scale * shift
    rh = 1 if task == "occupancy" else 3
    arr[:, rh] = arr[:, rh].clip(0, 100)
    arr[:, 1:] = arr[:, 1:].clip(0)
    copy = val.copy()
    copy[cols] = arr
    return copy


def benchmark(model, sample, window, repetitions):
    # Shared CPU deployment. Raw bounded input includes available causal context.
    proc = psutil.Process(os.getpid())
    batch = sample.iloc[: min(len(sample), 256)]
    singles = [
        sample.iloc[max(0, i - window + 1) : i + 1]
        for i in np.linspace(0, len(sample) - 1, repetitions, dtype=int)
    ]

    def infer(frame, last_only=False):
        return (
            model.decide(frame, last_only)
            if model.task == "occupancy"
            else model.predict(frame, last_only)
        )

    with threadpool_limits(limits=1):
        for frame in singles[:5]:
            infer(frame, True)

        base = proc.memory_info().rss
        readings = [base]
        stop = threading.Event()

        def sample_rss():
            while not stop.wait(0.005):
                readings.append(proc.memory_info().rss)

        monitor = threading.Thread(target=sample_rss)
        monitor.start()
        try:
            times = []
            for frame in singles:
                t = time.perf_counter_ns()
                infer(frame, True)[0]
                times.append((time.perf_counter_ns() - t) / 1e6)
            start = time.perf_counter()
            for _ in range(5):
                infer(batch)
            throughput = 5 * len(batch) / (time.perf_counter() - start)
        finally:
            stop.set()
            monitor.join()
        readings.append(proc.memory_info().rss)
    return dict(
        latency_p50_ms=float(np.percentile(times, 50)),
        latency_p95_ms=float(np.percentile(times, 95)),
        latency_p99_ms=float(np.percentile(times, 99)),
        throughput_rows_s=throughput,
        batch_rows=len(batch),
        repetitions=repetitions,
        rss_peak_bytes=max(readings),
        rss_delta_bytes=max(readings) - base,
        device="cpu",
        machine=platform.machine(),
        cpu=cpu_name(),
        platform=platform.platform(),
    )


def pareto(rows):
    keys = ["selection_loss", "latency_p95_ms", "model_bytes"]
    for row in rows:
        row["pareto"] = not any(
            all(other[k] <= row[k] for k in keys)
            and any(other[k] < row[k] for k in keys)
            for other in rows
        )


def isolated_benchmark(path, frame, window, repetitions):
    import json
    import subprocess
    import sys

    from .data import HOME

    sensor_cols = COLS["occupancy"] + ["date"] if "date" in frame else COLS["ccpp"]
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "pgad.bench_worker", str(path.resolve())],
        cwd=HOME,
        input=pickle.dumps((frame[sensor_cols], window, repetitions)),
        stdout=subprocess.PIPE,
        env=env,
        check=True,
    )
    return json.loads(proc.stdout)


def cpu_name():
    from pathlib import Path

    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()
