"""Independent offline ledger, clock and strip checks for the fixed 60-event panel."""

import json, hashlib
from pathlib import Path
import numpy as np

LOCK = "c49629157abc807c7329962fa8be60a0f7d3b8c75c659159f3fde8cbf9060563"
FRAME = 2.56e-6
TICK = 384 * FRAME
STEP = 400 / 1024
TAGS = ["all", "A", "B"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def arrays(p, sums):
    with np.load(p, allow_pickle=False) as n:
        x = dict(n)
    assert {k: sha(v.tobytes()) for k, v in x.items()} == sums
    assert all(np.isfinite(v).all() for v in x.values())
    return x


def verify_ledger(root):
    cache = root / "cache/trial"
    m = read(root / "trial/manifest.json")
    r = read(root / "trial/receipts.json")
    lock = cache / "predictions.json"
    l = read(lock)
    assert sha(lock.read_bytes()) == r["lock_hash"] == LOCK
    assert l == r["forecast_lock"]
    ids = m["event_ids"]
    assert len(set(ids.values())) == 60 and set(ids) == set(l["hashes"]) == set(
        r["archive"]
    )
    assert sorted(ids)[::59] == ["FRB20190130B", "FRB20190614A"]
    logs = [json.loads(t) for t in (cache / "traffic.jsonl").read_text().splitlines()]
    assert sum(t["charged"] for t in logs) == r["traffic"] <= m["max_bytes"]
    for name, eid in ids.items():
        path = lambda s: cache / (name + "." + s)
        assert sha(path("forecast.json").read_bytes()) == l["hashes"][name]
        d = read(path("forecast.json"))
        b = read(path("beam.json"))
        co = read(path("coarse.json"))
        o = read(path("outcome.json"))
        assert r["archive"][name] == {"forecast": d, "measurement": o}
        assert b["name"] == f"{name}_{eid}_beamformed.h5"
        assert d["ok"] and d["name"] == o["name"] == name
        assert d["event_id"] == eid == co["obs"]["event_id"]
        assert d["source"] == co["digest"] and o["commit"] == LOCK
        assert d["clock"] == b["digest_clock"] and d["frequencies"] == b["digest_freq"]
        assert d["range"] == [b["lo"], b["hi"]]
        assert d["utc"] <= l["utc"] < o.get("start", o["utc"]) <= o["utc"]
        z = arrays(path("coarse.npz"), co["arrays"])
        p = arrays(path("forecast.npz"), d["predictions"])
        y = arrays(path("measured.npz"), o["arrays"]) if o["ok"] else {}
        calls = [
            (t["utc"], *map(int, t["label"].split()[1:3]))
            for t in logs
            if t["label"].split()[0] == b["name"]
        ]
        info, masks = geometry(b, co["obs"], z, p, d["diagnostics"], o, calls, l["utc"])
        yield name, info, masks, z, p, y, o


def geometry(b, obs, z, p, diag, o, calls, lock):
    lo, hi = b["lo"], b["hi"]
    nt, n = b["nt"], b["rows"]
    assert hi - lo == min(n, 144000000 // (8 * nt)) >= 16
    ids, f = np.array(b["id"]), np.array(b["f"])
    assert len(set(ids)) == n and np.array_equal(f, 800 - STEP * ids)
    assert np.array_equal(z["f"], 400 + STEP / 16 * (z["row"] + 8.5))
    # Recreate the nominal band selection using rolling sums over catalog weights.
    weight = np.interp(f, z["f"], z["fit"].clip(0).sum(axis=1), left=0, right=0)
    sums = np.lib.stride_tricks.sliding_window_view(weight, hi - lo).sum(axis=1)
    assert sums[lo] >= sums.max() - 1.0e-10
    assert b["tick"] == FRAME and abs(z["step"] - TICK) < 1.0e-8
    drift_ns = abs(z["dt"] - (np.arange(48) - 24) * TICK).max() * 1e9
    assert drift_ns < 10
    # Undo dedispersion. The per-channel coarse centers should lie on the half-tick lattice.
    base = obs["absolute_center"]
    dispersion = lambda v: float(z["dmc"] * z["dm"]) * (1 / v**2 - 1 / z["ref"] ** 2)
    lattice = (base + z["delay"] + dispersion(z["f"])) / TICK - 0.5
    lattice_err = abs(lattice - np.rint(lattice)).max() * TICK * 1e9
    assert lattice_err < 10
    mid = 0.5 * (z["delay"].min() + z["delay"].max())
    phase = (z["delay"] - mid) / float(z["step"])
    frame = np.array(b["clocks"])
    clock_err = abs((frame - frame.min()) * FRAME - b["t0"]).max() * 1e6
    assert clock_err < 1
    # High-rate sample zero offset in 12-frame bins. A rounded bin is mapped to that index.
    relative = (frame * FRAME - (base + mid) - dispersion(f)) / (12 * FRAME)
    start = np.rint(relative).astype(int) + 784
    info = dict(
        lattice_ns=float(lattice_err),
        crop_drift_ns=float(drift_ns),
        drift_us=float(clock_err),
        residual_mid_tick=float(mid / TICK),
        nominal=hi - lo,
        rounding_us=float((abs(relative - np.rint(relative)) * 12 * FRAME * 1e6).max()),
    )
    # Check all logged ranges before and after the prediction lock.
    loc = lambda j: b["begin"] + 8 * nt * j

    def overlap(x, y, a, h):
        return max(0, min(y, h) - max(x, a))

    log = dict(
        requests=0,
        raw_calls=0,
        selected_calls=0,
        raw=0,
        selected=0,
        window=0,
        central=0,
    )
    after = []
    for utc, x, last in calls:
        end = last + 1
        if utc >= lock:
            assert loc(lo) <= x < end <= loc(hi)
            after.append((x, end))
            continue
        assert end - x <= 131072
        log["requests"] += 1
        for key, a, h in [("raw", 0, n), ("selected", lo, hi)]:
            v = overlap(x, end, loc(a), loc(h))
            log[key] += v
            log[key + "_calls"] += int(v > 0)
        if not overlap(x, end, loc(lo), loc(hi)):
            continue
        for i in range(lo, hi):
            for pol in (0, 1):
                byte = loc(i) + pol * 4 * nt
                for key, a, h in [("window", 0, 1536), ("central", 272, 1296)]:
                    a0 = max(0, a - start[i])
                    h0 = min(nt // 12, h - start[i])
                    log[key] += int(overlap(x, end, byte + 48 * a0, byte + 48 * h0))
    done = loc(lo)
    for x, end in sorted(after):
        assert x <= done
        done = max(end, done)
    assert done == loc(hi)
    info.update(log)
    if o["ok"]:
        assert o["input"]["first"] == loc(lo) and o["input"]["stop"] == loc(hi)
    # Nearest nominal coarse-to-beam match by integer channel, without interpolation.
    channel = np.rint((800 - z["f"]) / STEP).astype(int)
    ids = ids[lo:hi]
    side = np.select([(ids % 8) <= 2, (ids % 8 >= 4) & (ids % 8 <= 6)], [1, 2], 0)
    gap = abs(ids[side == 1, None] - ids[None, side == 2]).min() * STEP
    assert gap >= 2 * STEP
    info["guard_mhz"] = float(gap)
    g = np.floor(16 * (phase + 0.5)).astype(int).clip(0, 15)
    sig = (z["y"] - z["noise"][0, :, None]) / z["noise"][1, :, None]
    masks = {}
    for i, tag in enumerate(TAGS):
        match = np.isin(channel, ids[side == i] if i else ids)
        other = (side == 3 - i) if i else (side >= 0)
        if i:
            assert not np.isin(channel[match], ids[other]).any()
        counts = np.bincount(g[match], minlength=16)
        assert counts.min() >= 2 and match.sum() >= 128
        assert [int(match.sum()), int(counts.min()), int(counts.max())] == [
            diag[tag][k] for k in ("n", "min_bin", "max_bin")
        ]
        # Staggered is the rectified binned network input at float32 precision.
        stack = np.stack(
            [sig[match & (g == j)].mean(axis=0) for j in range(16)], axis=-1
        )
        stack = (
            (stack * np.sqrt(match.sum() / 16)).clip(0).astype(np.float32).reshape(-1)
        )
        assert np.array_equal(stack, p[tag + "__staggered"])
        if o["ok"]:
            assert 10 <= o["stats"][tag]["channels"] <= other.sum()
        masks[tag] = match
    assert not (masks["A"] & masks["B"]).any()
    return info, masks
