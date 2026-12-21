"""Immutable cohort, input paths, and provenance for an independent temporal test."""

from pathlib import Path
import json, sys, shutil
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "sampling"))
import numpy as np
from intake import sha

CACHE = PROJECT / "cache" / "trial"
BEAM = 144_000_000
BLOCK = 24_000_000
COARSE_MAX = 160_000_000
CEILING = 13_000_000_000
GATE = 5_000_000_000
RUN = HERE / "plan.lock.json"
PROTOCOL = HERE / "manifest.json"
NAMES = json.loads((HERE / "identity.json").read_bytes())["names"]
assert len(NAMES) == 140 and NAMES[34]["name"] == "FRB20190124F"
UNSEEN = [r for r in NAMES[35:] if not r["group"]]
assert len(UNSEEN) == 92
IDS = {r["name"]: r["event_id"] for r in UNSEEN[:60]}
assert (
    len(IDS) == 60 and len(set(IDS.values())) == 60 and list(IDS)[-1] == "FRB20190614A"
)
METHODS = (
    "timed",
    "blind",
    "catalog",
    "positive_5",
    "positive_18",
    "positive_60",
    "positive_160",
    "gaussian",
    "pool",
    "inverse_pool",
    "smooth_pool",
    "staggered",
    "smooth",
    "ridge",
    "noise",
    "empty",
    "reverse",
    "scramble",
    "tail_phase",
    "tail_fold",
    "gauss_phase",
    "gauss_fold",
    "spectrum_scaled",
    "fluence_scaled",
    "spectrum_legacy",
    "fluence_legacy",
    "classical_pair",
    "learned_pair",
    "blind_pair",
)
BLIND = ("blind", "tail_fold", "gauss_fold", "pool", "smooth_pool", "inverse_pool")
AWARE = (
    "catalog",
    "positive_5",
    "positive_18",
    "positive_60",
    "positive_160",
    "gaussian",
    "staggered",
    "smooth",
    "ridge",
    "tail_phase",
    "gauss_phase",
    "spectrum_scaled",
    "fluence_scaled",
    "spectrum_legacy",
    "fluence_legacy",
    "classical_pair",
)
TRIAL_GROUPS = ("all", "A", "B")


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def mkdir():
    CACHE.mkdir(parents=True, exist_ok=True)
    guard()


def guard():
    if (PROJECT / "PAUSE").exists() or (HERE / "PAUSE").exists():
        raise RuntimeError("paused by operator")
    if shutil.disk_usage(PROJECT).free < GATE + 180_000_000:
        raise RuntimeError("disk reserve")


def verify():
    if not __debug__:
        raise SystemExit("enable assertions")
    spec = json.loads(RUN.read_bytes())["snapshot"]
    assert sha(PROTOCOL.read_bytes()) in spec["command"]
    assert spec["stage"] == "confirmation" and spec["parent_run"] == "echo-stagger"
    identity = json.loads(PROTOCOL.read_bytes())
    assert identity["event_ids"] == IDS
    for name, value in identity["program"].items():
        if sha((PROJECT / name).read_bytes()) != value:
            raise ValueError("source changed " + name)


def file(k, name):
    if k not in IDS:
        raise ValueError("outside test allocation")
    return CACHE / (k + "." + name)


def persist(path, body):
    data = (json.dumps(body, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    if path.exists():
        if sha(data) != sha(path.read_bytes()):
            raise ValueError("refuses to overwrite " + path.name)
        return
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def pack(path, arrays):
    # No pickled arrays. Machine timestamps are outside the digest of array data.
    checks = {k: sha(v.tobytes()) for k, v in arrays.items()}
    for v in arrays.values():
        if v.dtype.hasobject:
            raise ValueError("objects are not data arrays")
    if path.exists():
        unpack(path, checks)
        return checks
    temp = path.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    if temp.stat().st_size > 64_000_000:
        raise ValueError("unexpected cache size")
    temp.replace(path)
    return checks


def unpack(path, checks):
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != set(checks):
            raise ValueError("archive keys")
        arrays = {k: f[k] for k in f.files}
    for k, v in arrays.items():
        if sha(v.tobytes()) != checks[k]:
            raise ValueError("changed " + path.name + " " + k)
    return arrays


def meter_total():
    p = CACHE / "traffic.jsonl"
    if not p.exists():
        return 0
    return sum(int(json.loads(s)["charged"]) for s in p.read_text().splitlines())


def charge(amount, label):
    if amount < 0 or amount + meter_total() > CEILING:
        raise RuntimeError("network limit")
    with (CACHE / "traffic.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(dict(utc=stamp(), charged=amount, label=label)) + "\n")
