"""Complete disjoint seeds of the archived CCPP CfC using the existing fold cache."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import time

from filelock import FileLock
from threadpoolctl import threadpool_limits

from ..config import load
from ..data import HOME, partition
from ..experiment import environment, validation
from .screen import read


def run_seed(seed):
    run = HOME / "runs/etapa3/ccpp"
    options = read(HOME / "config/etapa3-ccpp.json")
    cfg = load("unrestricted", options)
    frame = partition("ccpp", gap=cfg["gap"])
    archive = read(HOME.parent / "data/05_model_input/eixo_b_best_params.json")
    spec = dict(model="legacy-LNN", view="legacy", window=1, params=archive["LNN"]["params"])
    start = time.perf_counter()
    with threadpool_limits(limits=cfg["workers"]):
        prediction, training_seconds = validation(run, "ccpp", frame, spec, cfg, seed)
    print(f"CCPP CfC seed {seed}: {len(prediction)} previsões, {training_seconds:.1f} s de treino, "
          f"{time.perf_counter()-start:.1f} s nesta execução", flush=True)


def main():
    run = HOME / "runs/etapa3/ccpp"
    with FileLock(str(run / "writer.lock"), timeout=0):
        cfg = load("unrestricted", read(HOME / "config/etapa3-ccpp.json"))
        environment(run, "ccpp", cfg)
        with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
            list(pool.map(run_seed, cfg["seeds"]))


if __name__ == "__main__":
    main()
