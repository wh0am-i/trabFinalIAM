import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


def key(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


@contextmanager
def atomic(path, mode="wb"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as out:
        name = out.name
        try:
            yield out
            out.flush()
            os.fsync(out.fileno())
            out.close()
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)


def save_json(path, value):
    with atomic(path, "w") as out:
        json.dump(value, out, indent=2, allow_nan=False)
