"""Produce a prediction ledger without reading a single high-rate power value."""

from common import (
    IDS,
    METHODS,
    CACHE,
    file,
    pack,
    unpack,
    persist,
    stamp,
    guard,
    meter_total,
    sha,
)
from acquire import Bounded, design_inputs, inventory, Declined, Absent
from separation import forecasts, parts
from predict import coverage
from sideband import alias_design
import json, numpy as np


def design(z, par, centers, lines):
    """Match only the archive's frequency inventory, without quality or power labels."""
    result = {}
    arrays = {}
    for tag, (a, b) in parts(lines).items():
        if tag != "all" and (min(a.sum(), b.sum()) < 10):
            result[tag] = dict(failed="fewer than ten reference centers")
            continue
        if tag != "all":
            assert not (a & b).any()
            assert np.min(np.abs(centers[a, None] - centers[None, b])) > 0.58
        selected = centers[a]
        mask = coverage(z, np.sort(selected))
        if mask.sum() < 128:
            result[tag] = dict(failed="too few coarse channels")
            continue
        try:
            curves, stats = forecasts(z, par, selected)
        except ValueError as exc:
            if str(exc) != "inadequate sampling":
                raise
            result[tag] = dict(failed="insufficient phase occupancy")
            continue
        assert set(curves) == set(METHODS)
        for k, r in curves.items():
            assert r.shape == (768,) and np.all(np.isfinite(r))
            arrays[tag + "__" + k] = r
        for k, c in alias_design(z, mask).items():
            arrays[tag + "__alias_" + k] = c
        result[tag] = stats
    if "failed" in result["all"]:
        raise Declined(result["all"]["failed"])
    return result, arrays


def before(k, client):
    if file(k, "forecast.json").exists():
        rec = json.loads(file(k, "forecast.json").read_bytes())
        if rec["ok"]:
            unpack(file(k, "forecast.npz"), rec["predictions"])
        return rec
    guard()
    try:
        z, m = design_inputs(k, client)
        beam = inventory(k, z, client)
        lo, hi = beam["lo"], beam["hi"]
        g, arr = design(
            z, m["params"], np.array(beam["f"][lo:hi]), np.array(beam["id"][lo:hi])
        )
        assert not file(k, "outcome.json").exists()
        rec = dict(
            name=k,
            event_id=IDS[k],
            utc=stamp(),
            ok=True,
            source=m["digest"],
            bytes=m["size"],
            clock=beam["digest_clock"],
            frequencies=beam["digest_freq"],
            range=[lo, hi],
            diagnostics=g,
            predictions=pack(file(k, "forecast.npz"), arr),
        )
    except (Declined, Absent) as exc:
        rec = dict(name=k, event_id=IDS[k], utc=stamp(), ok=False, reason=str(exc))
    persist(file(k, "forecast.json"), rec)
    return rec


def index():
    return {k: sha(file(k, "forecast.json").read_bytes()) for k in IDS}


def all_before():
    log = CACHE / "predictions.json"
    client = Bounded()
    for j, k in enumerate(IDS):
        v = before(k, client)
        print(
            j + 1, k, "forecast" if v["ok"] else v["reason"], meter_total(), flush=True
        )
    records = index()
    if log.exists():
        assert json.loads(log.read_bytes())["hashes"] == records
    else:
        persist(log, dict(hashes=records, utc=stamp()))
    print("ALL FORECASTS LOCKED", sha(log.read_bytes()))


def verify_forecasts():
    path = CACHE / "predictions.json"
    assert json.loads(path.read_bytes())["hashes"] == index()
    return sha(path.read_bytes())
