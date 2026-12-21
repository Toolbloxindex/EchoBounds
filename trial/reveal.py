"""Dated comparison against measured high time resolution. No tuning or lag fitting."""

import json
from common import METHODS, IDS, guard, stamp, pack, unpack, persist, file, meter_total
from acquire import Bounded, slice_power, Declined, Absent
from forecast import verify_forecasts
from separation import parts
from sideband import alias_score
from anchored import physical_reference, aligned_loss, TIME
from study import STEP_MS
from separation import fft_score


def reduce(p, frame, z, meta):
    arrays = {}
    notes = {}
    for tag, (a, b) in parts(p["line"]).items():
        try:
            y, v, stats = physical_reference(p, frame, z, meta, b)
        except ValueError as exc:
            if str(exc) not in ("few channels", "clock overlap"):
                raise
            notes[tag] = dict(failed=str(exc))
            continue
        stats["coverage"] = float(v[abs(TIME) < 16 * STEP_MS].mean())
        stats["whole"] = float(v.mean())
        notes[tag] = stats
        arrays[tag + "_target"] = y
        arrays[tag + "_valid"] = v
    return notes, arrays


def compare(estimate, actual, stats, design):
    result = {}
    for tag, row in stats.items():
        refused = design[tag].get("failed") or row.get("failed")
        if not refused:
            if row["coverage"] < 0.75:
                refused = "central coverage"
            elif tag == "all" and row["snr"] < 8.0:
                refused = "reference SNR below eight"
            elif tag == "all" and abs(row["peak_ms"]) >= 16 * STEP_MS:
                refused = "peak outside scoring window"
        if refused:
            result[tag] = dict(failed=refused)
            continue
        signal = actual[tag + "_target"]
        mask = actual[tag + "_valid"]
        curves = {k: estimate[tag + "__" + k] for k in METHODS}
        marker = tag + "__alias_"
        co = {k[len(marker) :]: v for k, v in estimate.items() if k.startswith(marker)}
        normal = aligned_loss(signal, mask, curves, 0.1)
        sharp = aligned_loss(signal, mask, curves, 0.05)
        wide = aligned_loss(signal, mask, curves, 0.20)
        fourier = fft_score(signal, mask, curves)
        alias = alias_score(co, signal, mask, curves["spectrum_scaled"])
        result[tag] = dict(
            loss=normal, sharp=sharp, broad=wide, fft=fourier, alias=alias
        )
    return result


def one(k, client, commit):
    start = json.loads(file(k, "forecast.json").read_bytes())
    if not start["ok"]:
        return dict(ok=False, reason=start["reason"], stage="forecast")
    if file(k, "outcome.json").exists():
        rec = json.loads(file(k, "outcome.json").read_bytes())
        assert rec["commit"] == commit
        return rec
    assert start["event_id"] == IDS[k]
    guard()
    try:
        beam = json.loads(file(k, "beam.json").read_bytes())
        assert (
            beam["digest_clock"] == start["clock"]
            and beam["digest_freq"] == start["frequencies"]
        )
        assert start["range"] == [beam["lo"], beam["hi"]]
        cq = json.loads(file(k, "coarse.json").read_bytes())
        z = unpack(file(k, "coarse.npz"), cq["arrays"])
        when = stamp()
        p, frame, rec = slice_power(k, beam, client)
        stats, actual = reduce(p, frame, z, cq["obs"])
        rec = dict(
            name=k,
            ok=True,
            commit=commit,
            start=when,
            utc=stamp(),
            input=rec,
            stats=stats,
            arrays=pack(file(k, "measured.npz"), actual),
        )
    except (Declined, Absent) as exc:
        rec = dict(
            name=k,
            ok=False,
            commit=commit,
            stage="comparison",
            reason=str(exc),
            utc=stamp(),
        )
    persist(file(k, "outcome.json"), rec)
    return rec


def all_after():
    locked = verify_forecasts()
    client = Bounded()
    for no, k in enumerate(IDS):
        v = one(k, client, locked)
        print(
            no + 1, k, "measured" if v["ok"] else v["reason"], meter_total(), flush=True
        )
    print("Acquisition complete", meter_total())


def score_all():
    commit = verify_forecasts()
    records = {}
    for k in IDS:
        design = json.loads(file(k, "forecast.json").read_bytes())
        if not design["ok"]:
            records[k] = dict(status=design["reason"], stage="forecast")
            continue
        obs = json.loads(file(k, "outcome.json").read_bytes())
        assert obs["commit"] == commit
        if not obs["ok"]:
            records[k] = dict(status=obs["reason"], stage=obs["stage"])
            continue
        cube = unpack(file(k, "forecast.npz"), design["predictions"])
        target = unpack(file(k, "measured.npz"), obs["arrays"])
        scores = compare(cube, target, obs["stats"], design["diagnostics"])
        records[k] = dict(
            status=scores["all"].get("failed", "ok"),
            stage="graded",
            scores=scores,
            diagnostic=obs["stats"],
            input=design["diagnostics"],
        )
    return records
