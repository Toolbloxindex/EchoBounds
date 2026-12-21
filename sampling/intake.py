"""Fetch only the 35 early public CHIME observations. Retain a numerical crop locally."""

from pathlib import Path
from io import BytesIO
from datetime import datetime, timezone
import argparse, hashlib, json, shutil, time
import requests
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "cache" / "stagger"
RECORD = HERE / "intensity"
LOG = CACHE / "traffic.jsonl"
MAX_CUMULATIVE = 1_500_000_000
MAX_SINGLE = 160_000_000
BASE = "https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/files/vault/AstroDataCitationDOI/CISTI.CANFAR/25.0066/data/dynamic_spectra/data/"
DEVELOPMENT = [
    ["FRB20181209A", 22154974],
    ["FRB20181213A", 22310619],
    ["FRB20181214C", 22457855],
    ["FRB20181215B", 22574084],
    ["FRB20181219C", 23070533],
    ["FRB20181220A", 23232723],
    ["FRB20181221A", 23438043],
    ["FRB20181221B", 23463808],
    ["FRB20181222E", 23526901],
    ["FRB20181223C", 23613379],
    ["FRB20181224E", 23723094],
    ["FRB20181225A", 23789294],
    ["FRB20181226A", 23891929],
    ["FRB20181226D", 23907110],
    ["FRB20181226E", 23948798],
    ["FRB20181228B", 24114218],
    ["FRB20181229A", 24194876],
    ["FRB20181231A", 24342210],
    ["FRB20181231B", 24365582],
    ["FRB20181231C", 24366209],
    ["FRB20190102A", 24510924],
    ["FRB20190102B", 24512726],
    ["FRB20190103C", 24644651],
    ["FRB20190106B", 25281508],
    ["FRB20190110A", 25660576],
    ["FRB20190110C", 25677682],
    ["FRB20190111B", 25884250],
    ["FRB20190115B", 26690059],
    ["FRB20190116A", 26804245],
    ["FRB20190117A", 27052203],
    ["FRB20190118A", 27112562],
    ["FRB20190121A", 27618689],
    ["FRB20190122C", 27687783],
    ["FRB20190124B", 28012492],
    ["FRB20190124F", 28129879],
]
NAMES = tuple(k for k, num in DEVELOPMENT)
EVENTS = dict(DEVELOPMENT)
FIRST = NAMES[:12] + NAMES[19:21]
FIELDS = (
    "y",
    "fit",
    "f",
    "row",
    "step",
    "dt",
    "delay",
    "noise",
    "dmc",
    "dm",
    "ref",
    "peak",
    "index",
)
assert len(DEVELOPMENT) == 35 and max(NAMES) == "FRB20190124F" and len(set(NAMES)) == 35


def sha(b):
    return hashlib.sha256(b).hexdigest()


def summary(fields):
    return {
        k: [
            str(fields[k].dtype),
            list(fields[k].shape),
            sha(np.ascontiguousarray(fields[k]).tobytes()),
        ]
        for k in FIELDS
    }


def crop(k, b):
    with h5py.File(BytesIO(b), "r") as f:
        assert int(f.attrs["event_id"]) == EVENTS[k]
        assert bool(f.attrs["is_dedispersed"])
        n, m = f["data"].shape
        if n != 16384 or not 60 <= m <= 1800:
            return None, dict(reason="time or frequency grid", n=n, m=m)
        freq = f["index_map/freqs"][:]
        g = f["good_freq"][:]
        data = f["data"][:]
        q = f["flag"][:] & np.isfinite(data)
        assert freq.shape == (n,) and np.all(np.diff(freq) > 0)
        t = f["index_map/times"][:]
        step = float(f.attrs["res_time"])
        j = int(np.argmin(abs(t - f.attrs["center_time"])))
        if not (
            np.allclose(np.diff(t), step, atol=5e-9) and abs(step - 0.00098304) < 1e-8
        ):
            return None, dict(
                reason="incompatible timing",
                step=step,
                actual_step=float(np.median(np.diff(t))),
                range=float(np.ptp(np.diff(t))),
            )
        lo = j - 24
        hi = j + 24
        if min(lo, m - hi) < 5:
            return None, dict(reason="insufficient baseline", lo=lo, m=m, hi=hi)
        gap = 0 if m < 76 else 5
        side = np.r_[0 : lo - gap, hi + gap : m]
        keep = g & q[:, lo:hi].all(1) & (q[:, side].mean(1) >= 0.90)
        if keep.sum() < 128:
            return None, dict(
                reason="too few usable channels", retained=int(keep.sum())
            )
        side_ok = q[keep][:, side]
        side_y = data[keep][:, side].astype(float)
        side_y[~side_ok] = np.nan
        mean = np.nanmean(side_y, 1)
        std = np.nanstd(side_y, 1, ddof=1)
        ok = np.isfinite(std) & (std > 0)
        rows = np.flatnonzero(keep)[ok]
        mean = mean[ok]
        std = std[ok]
        y = data[rows, lo:hi]
        fit = f["model"][:, lo:hi][rows]
        # All full-band catalog fits are recorded only as comparator information.
        # The target array and all channel numbers are observed, not fitted.
        dmc = float(f.attrs["dm_const"])
        dm = float(f.attrs["dm_incoherent"])
        ref = float(f.attrs["ref_freq"])
        f0 = freq[rows]
        centers = f["times"][:, j][rows]
        delay = centers - t[j] - dmc * dm * (f0 ** (-2) - ref ** (-2))
        dt = t[lo:hi] - t[j]
        assert np.all(np.isfinite(y)) and 0 < len(rows) <= 16384
        params = json.loads(f.attrs["burst_parameters_json"])
        a = np.asarray(params["arrival_time"])
        peaks = (a - t[j]) * 1000
        meta = {
            "channels": len(rows),
            "samples": m,
            "begin": lo,
            "event_id": EVENTS[k],
            "components": len(a),
            "dm": dm,
            "dm_const": dmc,
            "tick": step,
            "pulses_ms": np.round(peaks, 6).tolist(),
            "widths_ms": [round(1000 * v, 8) for v in params["burst_width"]],
            "absolute_center": float(t[j]),
            "spread_tick": float(np.ptp(delay) / step),
        }
        fields = dict(
            y=y,
            fit=fit,
            f=f0,
            row=rows,
            step=np.array(step),
            dt=dt,
            delay=delay,
            noise=np.stack((mean, std)),
            dmc=np.array(dmc),
            dm=np.array(dm),
            ref=np.array(ref),
            peak=peaks,
            index=np.array(j),
        )
        return fields, meta


def result_path(k):
    if k not in NAMES:
        raise KeyError("outside development allocation")
    return CACHE / (k + ".npz")


def record_path(k):
    if k not in NAMES:
        raise KeyError("outside development allocation")
    if k in ("FRB20181226A", "FRB20181231B", "FRB20190102B"):
        (RECORD / "short").mkdir(parents=True, exist_ok=True)
        return RECORD / "short" / (k + ".json")
    return RECORD / (k + ".json")


def check(k):
    path = result_path(k)
    rec = json.loads(record_path(k).read_bytes())
    if rec["event_id"] != EVENTS[k]:
        raise ValueError("changed event")
    if rec["status"] != "OK":
        return rec["status"]
    with np.load(path, allow_pickle=False) as data:
        if summary(data) != rec["arrays"]:
            raise ValueError("changed arrays")
    return "OK"


def read(k):
    if check(k) != "OK":
        raise FileNotFoundError(k)
    with np.load(result_path(k), allow_pickle=False) as data:
        return {key: data[key] for key in FIELDS}


def receipt(k, meta):
    pin = record_path(k)
    if pin.exists():
        old = json.loads(pin.read_bytes())
        if old.get("status") == "OK":
            if old != meta:
                raise ValueError("archive differs")
            return
        raise ValueError("use a fresh checkout for a failed receipt")
    pin.write_bytes(
        (json.dumps(meta, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    )


def used():
    if not LOG.exists():
        return 0
    return sum(json.loads(s)["bytes"] for s in LOG.read_text().splitlines())


def fetch(k, session):
    dest = result_path(k)
    ref = record_path(k)
    if dest.exists() or (
        ref.exists() and json.loads(ref.read_bytes())["status"] != "OK"
    ):
        return check(k)
    limit = min(MAX_SINGLE, MAX_CUMULATIVE - used())
    if limit < 1_000_000:
        raise OSError("traffic reserve")
    if shutil.disk_usage(HERE).free < 5_100_000_000:
        raise OSError("disk reserve")
    url = BASE + k + "_stokesi_dynamic_spectrum.h5"
    core = {"event_id": EVENTS[k], "source": url}
    raw = bytearray()
    try:
        with session.get(url, timeout=(20, 80), stream=True) as resp:
            if resp.status_code == 404:
                receipt(k, dict(core, status="missing"))
                return "missing"
            resp.raise_for_status()
            if resp.status_code != 200:
                raise ValueError("incomplete")
            if int(resp.headers.get("content-length", 0)) > limit:
                receipt(k, dict(core, status="oversize"))
                return "oversize"
            for b in resp.iter_content(131072):
                if not raw and b[:8] != b"\x89HDF\r\n\x1a\n":
                    raise ValueError("not HDF5")
                if len(b) + len(raw) > limit:
                    raise OSError("incomplete due to limit")
                raw.extend(b)
    finally:
        with LOG.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    dict(
                        k=k, bytes=len(raw), utc=datetime.now(timezone.utc).isoformat()
                    )
                )
                + "\n"
            )
    fields, meta = crop(k, raw)
    if fields is None:
        receipt(
            k,
            dict(
                core, status="limited", metadata=meta, bytes=len(raw), sha256=sha(raw)
            ),
        )
        return "limited"
    rec = dict(
        core,
        status="OK",
        metadata=meta,
        arrays=summary(fields),
        bytes=len(raw),
        sha256=sha(raw),
    )
    del raw
    receipt(k, rec)
    with dest.open("xb") as f:
        np.savez_compressed(f, **fields)
    return check(k)


def main():
    if not __debug__:
        raise SystemExit("use assertions")
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--fetch", choices=("test", "first", "development"))
    args = p.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    RECORD.mkdir(exist_ok=True)
    batch = {"test": NAMES[19:21], "first": FIRST, "development": NAMES, None: NAMES}[
        args.fetch
    ]
    problems = []
    with requests.Session() as session:
        for k in batch:
            try:
                status = check(k) if args.check else fetch(k, session)
                print(k, status, used(), flush=True)
            except requests.RequestException as e:
                print(k, "incomplete", type(e).__name__, flush=True)
                problems.append(k)
                time.sleep(2)
    if problems:
        raise SystemExit("retry " + str(problems))
    print("verified", len(batch), "names", used(), "bytes")


if __name__ == "__main__":
    main()
