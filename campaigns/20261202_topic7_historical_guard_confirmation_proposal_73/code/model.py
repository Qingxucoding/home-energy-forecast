"""G1: compare an explicit same-clock weekly median with the frozen U0 control."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor

C = Path(__file__).resolve().parents[1]
ROOT = C.parents[1]


def J(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def H(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")


def append(name, **record):
    with (C / name).open("a", encoding="utf-8") as file:
        file.write(json.dumps({"utc": now(), "job_id": os.getenv("SLURM_JOB_ID"), **record}) + "\n")
        file.flush()
        os.fsync(file.fileno())


def config(check_inputs=False):
    r = J(C / "registration.json")
    assert H(C / "protocol_v1.json") == r["protocol_sha256"]
    for name, sha in r["code_sha256"].items():
        assert H(C / name) == sha, name
    if check_inputs:
        for name, sha in r["inputs"].items():
            assert H(ROOT / name) == sha, name
    return J(C / "protocol_v1.json")


def archive(p, house):
    return ROOT / p["data"][house]["archive"]


def load(p, house, keys):
    file = archive(p, house)
    assert H(file) == p["data"][house]["sha256"]
    with np.load(file, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in keys}


def weekly_profile(x):
    """x[i, 24*d+j] maps to lead j at lag 7-d source days."""
    assert x.ndim == 2 and x.shape[1] == 168
    return np.median(x.reshape(-1, 7, 24), axis=1)


def fit(seed, x, labels, out, trees=64, resume_demo=False):
    out.mkdir(parents=True, exist_ok=False)
    hashes = {n: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
              for n, a in {"x": x, "labels": labels}.items()}
    write(out / "config.json", {"seed": seed, "trees": trees, "max_features": 1.0,
        "criterion": "squared_error", "min_samples_leaf": 5, "bootstrap": False,
        "train_rows": len(x), "features": x.shape[1], "arrays_sha256": hashes,
        "sklearn": sklearn.__version__, "numpy": np.__version__, "python": sys.version,
        "checkpoint_every": 16, "threads": 2})
    forest = ExtraTreesRegressor(n_estimators=0, min_samples_leaf=5,
        max_features=1.0, bootstrap=False, criterion="squared_error",
        warm_start=True, n_jobs=2, random_state=seed)
    t = time.monotonic()
    stride = min(16, trees // 2)
    for count in range(stride, trees + 1, stride):
        forest.n_estimators = count
        forest.fit(x, labels)
        current = out / "checkpoint.joblib"
        temp = out / "checkpoint.tmp"
        joblib.dump(forest, temp, compress=0)
        os.replace(temp, current)
        write(out / f"trees_{count}.json", {"trees": count, "checkpoint_sha256": H(current),
            "config_sha256": H(out / "config.json"), "tree_seeds": [e.random_state for e in forest.estimators_]})
        if resume_demo and count == stride:
            forest = joblib.load(current)
    return forest, time.monotonic() - t


def forecast(forest, x):
    x = np.asarray(x, dtype=np.float32)
    return np.maximum(np.expm1(np.mean([t.predict(x, check_input=False) for t in forest.estimators_], axis=0)), 0)


def metric(y, pred):
    error = pred - y
    return np.array([np.abs(error).mean(), np.sqrt(np.square(error).mean()),
                     np.abs(error.sum(axis=1)).mean()])

