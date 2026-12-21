"""Independently replay channel cuts and target construction on eight challenge records."""

from pathlib import Path
import numpy as np
import sys, json, hashlib, time, argparse, shutil
import requests

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "sampling"))
from subset import Meter

CASES = [
    "FRB20190130B",
    "FRB20190213D",
    "FRB20190502B",
    "FRB20190425A",
    "FRB20190214C",
    "FRB20190612A",
    "FRB20190519E",
    "FRB20190614A",
]
HOME = BASE / "cache/trial"
ROOT = BASE / "cache/audit"
LOG = ROOT / "transfer.jsonl"
LIMIT = 1_440_000_000
DOC = HERE / "detector.json"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def prior():
    if not LOG.exists():
        return 0
    return sum(int(json.loads(q)[3]) for q in LOG.read_text().splitlines())


def read(k, beam, client):
    assert k in CASES
    name = beam["name"]
    nt = beam["nt"]
    step = 8 * nt
    start = beam["begin"] + beam["lo"] * step
    stop = beam["begin"] + beam["hi"] * step
    assert (
        name.startswith(k + "_")
        and 0 < start < stop <= beam["file_bytes"]
        and stop - start <= 144_000_000
    )
    size = 24_000_000
    raw = bytearray()
    for pos in range(start, stop, size):
        last = min(pos + size, stop)
        for t in range(3):
            assert (
                not (BASE / "PAUSE").exists()
                and shutil.disk_usage(HERE).free > 5_000_000_000
            )
            if prior() + last - pos > LIMIT:
                raise ValueError("detector replay cap")
            with LOG.open("a", encoding="utf-8", newline="\n") as q:
                q.write(json.dumps([k, pos, last, last - pos, t]) + "\n")
            try:
                n, b = client.read(name, pos, last - 1)
                assert n == beam["file_bytes"] and len(b) == last - pos
                raw.extend(b)
                break
            except (OSError, requests.RequestException):
                if t == 2:
                    raise
                time.sleep(2 ** (t + 1))
    assert len(raw) == stop - start
    return raw


def reduce_channel(x):
    count = len(x[0]) // 12
    z = x[:, : count * 12].reshape((2, count, 12))
    ok = np.isfinite(z)
    both = np.logical_and.reduce(ok.sum(-1) >= 9, axis=0)
    if both.sum() * 2 < count:
        return
    per_pol = np.where(ok, z, 0.0).astype(float).sum(-1) / np.clip(ok.sum(-1), 1, None)
    power = np.float32((per_pol[0] + per_pol[1]) * 0.5).astype(float)
    if np.ptp(np.where(both, power, 0.0)) == 0:
        return
    power[~both] = np.nan
    center = np.median(power[both])
    spread = 1.4826 * np.median(np.abs(power[both] - center))
    return center, spread, power


def check(k, client, entry):
    original = entry["measurement"]
    meta = json.loads((HOME / f"{k}.beam.json").read_bytes())
    rec = entry["forecast"]
    assert meta["name"] == f"{k}_{rec['event_id']}_beamformed.h5"
    assert [meta["lo"], meta["hi"]] == rec["range"]
    z = json.loads((HOME / f"{k}.coarse.json").read_bytes())
    with np.load(HOME / f"{k}.coarse.npz", allow_pickle=False) as data:
        delay = data["delay"]
        center = z["obs"]["absolute_center"] + 0.5 * (min(delay) + max(delay))
        dm, dmc, ref = [float(data[n]) for n in ("dm", "dmc", "ref")]
    raw = read(k, meta, client)
    doc = dict(bytes=len(raw), power_sha=sha(raw))
    source = np.frombuffer(raw, dtype="<f4").reshape(-1, 2, meta["nt"])
    rows = []
    for j, u in enumerate(source):
        m = reduce_channel(u)
        if m is not None:
            rows.append((j + meta["lo"], *m))
    doc["usable"] = len(rows)
    if len(rows) < 12:
        assert not original["ok"] and original["reason"] == "valid beam support"
        return doc
    assert original["input"]["power"] == doc["power_sha"]
    assert original["input"]["retained"] == len(rows)
    del source, raw
    retained = [
        r for r in rows if r[1] > 0 and r[2] > 1e-12 and np.isfinite(r[1] + r[2])
    ]
    typical = np.median([sd / mu for j, mu, sd, w in retained])
    bins = []
    ids = []
    for j, mu, sd, p in retained:
        if not typical / 3 < sd / mu < typical * 3:
            continue
        # Work in hardware frames. One target cell contains 12 frames.
        f = meta["f"][j]
        delta = dmc * dm * (1 / (f * f) - 1 / (ref * ref))
        start = meta["clocks"][j]
        offset = round((start - (center + delta) / 0.00000256) / 12) + 784
        y = np.full(1536, np.nan)
        lo = max(0, offset)
        hi = min(offset + len(p), 1536)
        if lo < hi:
            y[lo:hi] = (p[lo - offset : hi - offset] - mu) / sd
        bins.append(y)
        ids.append(meta["id"][j])
    x = np.stack(bins)
    ids = np.asarray(ids, dtype=np.int64)
    assert len(np.unique(ids)) == len(ids)
    doc["subsets"] = {}
    with np.load(HOME / f"{k}.measured.npz", allow_pickle=False) as data:
        for t, mask in [
            ("all", np.ones(len(ids), bool)),
            ("A", np.isin(ids % 8, [4, 5, 6])),
            ("B", np.isin(ids % 8, [0, 1, 2])),
        ]:
            stats = original["stats"][t]
            assert stats["channels"] == int(mask.sum()) >= 10
            selected = x[mask]
            n = np.isfinite(selected).sum(0)
            good = 2 * n >= len(selected)
            y = np.nansum(selected, axis=0) / np.sqrt(n.clip(1))
            mean = np.median(y[good])
            scale = np.median(np.abs(y[good] - mean)) * 1.4826
            wave = np.where(good, (y - mean) / scale, 0.0)
            err = float(np.abs(data[t + "_target"] - wave).max())
            assert np.array_equal(data[t + "_valid"], good)
            assert err < 1e-8, (k, t, err)
            doc["subsets"][t] = dict(
                channels=len(selected),
                valid=int(good.sum()),
                error=round(err, 12),
                id_hash=sha(ids[mask].astype("<i4").tobytes()),
            )
    return doc


def main():
    if not __debug__:
        raise SystemExit("use ordinary Python")
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--record", action="store_true")
    modes.add_argument(
        "--repeat",
        action="store_true",
        help="perform a fresh bounded download and compare",
    )
    a = cli.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    rec = json.loads((BASE / "trial/receipts.json").read_bytes())["archive"]
    meter = Meter(LIMIT)
    out = {}
    for k in CASES:
        path = ROOT / f"{k}.json"
        if path.exists() and a.record:
            doc = json.loads(path.read_bytes())
        else:
            doc = check(k, meter, rec[k])
            if a.record:
                with path.open("x", encoding="utf-8", newline="\n") as q:
                    json.dump(doc, q, sort_keys=True, indent=2)
                    q.write("\n")
        out[k] = doc
        print(
            k,
            doc["usable"],
            len(doc.get("subsets", {})),
            "groups reproduced",
            prior(),
            flush=True,
        )
    if a.record:
        with DOC.open("x", encoding="utf-8", newline="\n") as q:
            json.dump(out, q, sort_keys=True, indent=2)
            q.write("\n")
    else:
        assert out == json.loads(DOC.read_bytes())
    print(
        "Selected bytes",
        sum(v["bytes"] for v in out.values()),
        "worst discrepancy",
        max(w["error"] for v in out.values() for w in v.get("subsets", {}).values()),
    )


if __name__ == "__main__":
    main()
