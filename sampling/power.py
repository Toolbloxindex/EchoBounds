"""Fetch only power samples at listed contiguous channels. Read no voltages."""

from datetime import datetime, timezone
import json, shutil, argparse
import h5py
import numpy as np
from intake import CACHE, HERE, NAMES, EVENTS, read, sha
from subset import Meter, Access

STORE = CACHE / "power"
RLOG = STORE / "traffic.jsonl"
REC = HERE / "beam"
BUDGET = 2_200_000_000
BLOCK = 24_000_000
INITIAL = (NAMES[19], NAMES[20])
GATE = 5_000_000_000


def count():
    if not RLOG.exists():
        return 0
    return sum(int(json.loads(l)["bytes"]) for l in RLOG.read_text().splitlines())


class Bounded(Meter):
    def __init__(self):
        super().__init__(BUDGET - count())

    def read(self, name, lo, hi):
        if self.bytes + hi - lo + 1 > self.total:
            raise OSError("traffic reserve")
        with RLOG.open("a", encoding="utf-8") as f:
            # Even a failed request is charged its full planned length here.
            f.write(
                json.dumps(
                    dict(
                        name=name,
                        offset=lo,
                        bytes=hi - lo + 1,
                        utc=datetime.now(timezone.utc).isoformat(),
                    )
                )
                + "\n"
            )
        return super().read(name, lo, hi)


def power_name(k):
    if k not in NAMES:
        raise KeyError("development records only")
    return f"{k}_{EVENTS[k]}_beamformed.h5"


def info(k, meter):
    name = power_name(k)
    total, buf = meter.read(name, 0, 131071)
    with Access(meter, name, total, 131072) as src:
        src.cache[0] = buf
        with h5py.File(src, "r") as f:
            ds = f["tiedbeam_power"]
            assert ds.ndim == 3 and ds.shape[1] == 2 and ds.dtype.str == "<f4"
            assert ds.compression is None and ds.chunks is None
            assert ds.id.get_offset() > 0
            freq = f["index_map/freq"][:]
            t0 = f["time0"][:]
            tick = float(f.attrs["delta_time"])
            assert len(freq) == len(t0) == len(ds) and abs(tick - 2.56e-6) < 1e-10
            assert 0 < ds.shape[0] <= 1024 and 1000 < ds.shape[2] < 4_000_000
            f0 = freq["centre"].astype(float)
            starts = t0["ctime"].astype(float)
            time0 = starts - starts.min()
            dm = float(ds.attrs["DM_coherent"])
            assert (
                np.isfinite(dm) and np.isfinite(time0).all() and np.isfinite(f0).all()
            )
            return dict(
                name=name,
                file_bytes=total,
                begin=int(ds.id.get_offset()),
                tick=tick,
                dm=dm,
                rows=len(ds),
                nt=ds.shape[2],
                f=f0.tolist(),
                t0=time0.tolist(),
                id=freq["id"].astype(int).tolist(),
                digest_freq=sha(freq.tobytes()),
                digest_clock=sha(t0.tobytes()),
            )


def select(meta, c, mx):
    # If the stream is large, use the contiguous group covering most
    # intensity-model energy. Select before opening independent samples.
    n = meta["rows"]
    lines = min(n, mx // (8 * meta["nt"]))
    if lines < 16:
        raise ValueError("too few channels for independent comparison")
    fc = np.array(meta["f"])
    if lines == n:
        return 0, lines
    src = np.clip(c["fit"], 0, None).sum(1)
    w = np.interp(fc, c["f"], np.nan_to_num(src), left=0, right=0)
    scores = np.convolve(w, np.ones(lines), mode="valid")
    start = int(np.argmax(scores))
    return start, start + lines


def prepare(k, meta, lo, hi, raw):
    f = np.array(meta["f"][lo:hi])
    t0 = np.array(meta["t0"][lo:hi])
    base = np.array(meta["id"][lo:hi])
    n = meta["nt"]
    block = np.frombuffer(raw, dtype="<f4").reshape(hi - lo, 2, n)
    # Store channel by time, 30.72 us bins. Integration precedes any plotting.
    d = 12
    power = block[:, :, : n // d * d].reshape((hi - lo, 2, n // d, d))
    # Each channel can have missing frames. Preserve absent bins explicitly.
    count = np.isfinite(power).sum(3)
    numer = np.nansum(power, axis=3, dtype=np.float64)
    both_pols = (count >= 9).all(1)
    y = (numer / np.maximum(count, 1)).mean(1).astype(np.float32)
    y[~both_pols] = np.nan
    keep = (both_pols.mean(1) >= 0.5) & (np.ptp(np.nan_to_num(y), axis=1) > 0)
    print(
        k,
        "valid double-polarization fraction",
        np.percentile(both_pols.mean(1), [0, 25, 50, 75, 100]),
        "channels",
        keep.sum(),
        flush=True,
    )
    if keep.sum() < 12:
        raise ValueError("too few valid channels")
    data = {
        "f": f[keep],
        "t": t0[keep],
        "dt": np.array(d * meta["tick"]),
        "dm": np.array(meta["dm"]),
        "line": base[keep],
        "power": y[keep],
    }
    return data


def verify(k):
    name = power_name(k)
    record = json.loads((REC / (k + ".json")).read_bytes())
    assert record["name"] == name and record["samples_sha256"]
    with np.load(STORE / (k + ".npz"), allow_pickle=False) as r:
        assert set(r.files) == set(record["arrays"])
        for a, b in record["arrays"].items():
            assert sha(r[a].tobytes()) == b
    return record


def load_power(k):
    verify(k)
    with np.load(STORE / (k + ".npz"), allow_pickle=False) as f:
        return {l: f[l] for l in f.files}


def collect(k, meter, mx):
    path = STORE / (k + ".npz")
    if path.exists():
        return verify(k)
    if shutil.disk_usage(HERE).free < GATE + 120_000_000:
        raise OSError("disk reserve")
    meta = info(k, meter)
    c = read(k)
    lo, hi = select(meta, c, mx)
    start = meta["begin"] + lo * 8 * meta["nt"]
    stop = meta["begin"] + hi * 8 * meta["nt"]
    assert stop <= meta["file_bytes"]
    print(k, "selection", lo, hi, "of", meta["rows"], "bytes", stop - start, flush=True)
    b = bytearray()
    for pos in range(start, stop, BLOCK):
        end = min(stop, pos + BLOCK) - 1
        size, block = meter.read(meta["name"], pos, end)
        if size != meta["file_bytes"]:
            raise OSError("changed length")
        b.extend(block)
        print(k, "received", len(b), flush=True)
    fields = prepare(k, meta, lo, hi, b)
    receipt = {key: v for key, v in meta.items() if key not in {"f", "t0", "id"}}
    receipt.update(
        indices=[lo, hi],
        first_byte=start,
        stop_byte=stop,
        samples_sha256=sha(b),
        arrays={a: sha(v.tobytes()) for a, v in fields.items()},
        usable_channels=len(fields["f"]),
    )
    dest = REC / (k + ".json")
    if dest.exists():
        if receipt != json.loads(dest.read_bytes()):
            raise ValueError("changed record")
    else:
        with dest.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(receipt, f, indent=2, sort_keys=True)
            f.write("\n")
    with path.open("xb") as f:
        np.savez(f, **fields)
    return verify(k)


def main():
    if not __debug__:
        raise SystemExit("use assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--get", nargs="+", choices=NAMES)
    cli.add_argument("--bytes", type=int, default=200_000_000)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not args.check and not args.get:
        raise SystemExit("choose --check or --get")
    REC.mkdir(exist_ok=True)
    STORE.mkdir(exist_ok=True, parents=True)
    meter = Bounded()
    names = args.get or sorted(p.stem for p in REC.glob("*.json"))
    if not names or not 1 <= args.bytes <= 250_000_000:
        raise ValueError("configuration")
    for k in names:
        rec = verify(k) if args.check else collect(k, meter, args.bytes)
        print(k, rec["usable_channels"], rec["nt"], rec["dm"], count(), flush=True)
    print("verified", len(names), count(), "bytes charged to local limit")


if __name__ == "__main__":
    main()
