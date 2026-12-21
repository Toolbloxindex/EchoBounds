"""Separate acquisition gates for slow intensity, frequency metadata and power."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path[:0] = [str(PROJECT / "trial"), str(PROJECT / "triage")]
from common import (
    stamp,
    sha,
    pack,
    unpack as unpack,
    persist,
    guard,
    verify,
    UNSEEN as inventory,
)
from subset import Access, Meter
from cutout import crop
from parameters import params
from intake import BASE
from power import select, prepare
from acquire import Declined, Absent
import time, requests, json, h5py, numpy as np

LATER = {r["name"]: r["event_id"] for r in inventory[60:]}
assert (
    len(LATER) == 32
    and list(LATER)[0] == "FRB20190614C"
    and list(LATER)[-1] == "FRB20190701D"
)
CACHE = PROJECT / "cache/later"
PLAN = ROOT / "plan.lock.json"
MANIFEST = ROOT / "manifest.json"
LIMIT = 6_800_000_000
BEAM = 144_000_000
CHUNK = 24_000_000
COARSE = 160_000_000


def current():
    verify()
    files = list(
        sorted(
            p for p in ROOT.iterdir() if p.suffix == ".py" or p.name == "PROTOCOL.md"
        )
    )
    files += [PROJECT / f"triage/{f}.py" for f in ["screen", "rivals", "feature"]]
    files += [PROJECT / "trial" / p for p in ["manifest.json", "plan.lock.json"]]
    return dict(
        ids=LATER,
        program={p.relative_to(PROJECT).as_posix(): sha(p.read_bytes()) for p in files},
    )


def confirm():
    assert current() == json.loads(MANIFEST.read_bytes())
    spec = json.loads(PLAN.read_bytes())["snapshot"]
    assert spec["parent_run"] == "echo-useful" and spec["stage"] == "confirmation"
    assert sha(MANIFEST.read_bytes()) in spec["command"]
    CACHE.mkdir(exist_ok=True, parents=True)
    guard()


def file(k, name):
    if k not in LATER:
        raise ValueError("outside new allocation")
    return CACHE / (k + "." + name)


def load(k, name):
    return json.loads(file(k, name + ".json").read_bytes())


def used():
    path = CACHE / "traffic.jsonl"
    return (
        sum(int(json.loads(z)["bytes"]) for z in path.read_text().splitlines())
        if path.exists()
        else 0
    )


def charge(k, n, kind, x=None):
    if k not in LATER or not 0 <= n <= LIMIT - used():
        raise RuntimeError("charge")
    with (CACHE / "traffic.jsonl").open("a", encoding="utf-8", newline="\n") as q:
        q.write(json.dumps(dict(k=k, utc=stamp(), bytes=n, kind=kind, lo=x)) + "\n")


def prior(keys, kind):
    return {k: sha(file(k, kind + ".json").read_bytes()) for k in keys}


def seal(kind):
    path = CACHE / (kind + ".lock.json")
    doc = prior(LATER, kind)
    if not path.exists():
        persist(path, dict(commit=doc, utc=stamp()))
    return commitment(kind)


def commitment(kind):
    path = CACHE / (kind + ".lock.json")
    assert json.loads(path.read_bytes())["commit"] == prior(LATER, kind)
    return sha(path.read_bytes())


def intensity(k, session):
    if k not in LATER:
        raise ValueError("name")
    p = file(k, "input.json")
    if p.exists():
        return load(k, "input")
    raw = bytearray()
    for attempt in range(3):
        guard()
        if used() + COARSE > LIMIT:
            raise RuntimeError("budget")
        raw.clear()
        try:
            with session.get(
                BASE + k + "_stokesi_dynamic_spectrum.h5", timeout=(15, 75), stream=True
            ) as r:
                if r.status_code == 404:
                    raise Absent("missing intensity")
                r.raise_for_status()
                if int(r.headers.get("Content-Length", 0)) > COARSE:
                    raise Declined("large intensity")
                for block in r.iter_content(131072):
                    raw.extend(block)
                    if len(raw) > COARSE:
                        raise Declined("large intensity")
            if raw[:8] != b"\x89HDF\r\n\x1a\n":
                raise ValueError("source")
            break
        except (OSError, requests.RequestException):
            if attempt == 2:
                raise
            time.sleep(2 ** (1 + attempt))
        finally:
            charge(k, len(raw), "intensity")
    z, meta = crop(LATER[k], raw)
    if z is None:
        raise Declined(meta["reason"])
    par = params(raw)["model"]
    if not np.isfinite(z["fit"]).all():
        raise Declined("nonfinite model")
    doc = dict(
        source=sha(raw),
        bytes=len(raw),
        obs=meta,
        params=par,
        arrays=pack(file(k, "input.npz"), z),
    )
    persist(p, doc)
    return doc


class Exact(Access):
    # Request only actual HDF5 client reads, without block prefetch.
    def __init__(self, meter, name, size):
        super().__init__(meter, name, size)
        self.ranges = []

    def readinto(self, buf):
        a, b = self.pos, min(self.n, self.pos + len(buf))
        if a >= b:
            return 0
        if not 0 <= a < b <= self.n or b - a > 131072:
            raise ValueError("unexpected extent")
        if (a, b) not in self.cache:
            if len(self.ranges) > 80:
                raise ValueError("unexpected number of metadata ranges")
            size, v = self.meter.read(self.name, a, b - 1)
            assert size == self.n and len(v) == b - a
            self.ranges.append([a, b])
            self.cache[(a, b)] = v
        buf[: b - a] = self.cache[(a, b)]
        self.pos = b
        return b - a


class Fetch(Meter):
    def __init__(self, phase):
        super().__init__(max(0, LIMIT - used()))
        assert phase in ("metadata", "power")
        commitment("priority")
        if phase == "power":
            commitment("predicted")
        self.phase = phase

    def read(self, name, lo, hi):
        k = name.split("_")[0]
        if k not in LATER or name != f"{k}_{LATER[k]}_beamformed.h5":
            raise ValueError("grid")
        cap = 131072 if self.phase == "metadata" else CHUNK
        if not 0 <= lo <= hi < lo + cap:
            raise ValueError("size")
        for attempt in range(3):
            guard()
            charge(k, hi + 1 - lo, self.phase, lo)
            try:
                return super().read(name, lo, hi)
            except (OSError, requests.RequestException) as e:
                if "404" in str(e):
                    raise Absent("missing beam") from None
                if attempt == 2:
                    raise
                time.sleep(2 ** (1 + attempt))


def info(name, event_id, meter):
    total, buf = meter.read(name, 0, 7)
    with Exact(meter, name, total) as src:
        assert buf == b"\x89HDF\r\n\x1a\n"
        src.cache[(0, 8)] = buf
        src.ranges.append([0, 8])
        with h5py.File(src, "r") as f:
            assert int(f.attrs["event_id"]) == int(event_id)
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
            v = dict(
                name=name,
                file_bytes=total,
                begin=int(ds.id.get_offset()),
                tick=tick,
                dm=dm,
                rows=len(ds),
                nt=ds.shape[2],
                f=f0.tolist(),
                t0=time0.tolist(),
                clocks=t0["fpga_count"].astype(np.int64).tolist(),
                id=freq["id"].astype(int).tolist(),
                digest_freq=sha(freq.tobytes()),
                digest_clock=sha(t0.tobytes()),
            )
            first = v["begin"]
            last = first + 8 * v["nt"] * v["rows"]
            assert 0 < first < last <= total
            for lo, hi in src.ranges:
                assert hi <= first or lo >= last, (
                    "metadata overlap",
                    lo,
                    hi,
                    first,
                    last,
                )
            return v, src.ranges


def band(k, z, client):
    if file(k, "band.json").exists():
        return load(k, "band")
    name = f"{k}_{LATER[k]}_beamformed.h5"
    m, regions = info(name, LATER[k], client)
    if min(m["rows"], BEAM // (8 * m["nt"])) < 16:
        raise Declined("sparse beam support")
    lo, hi = select(m, z, BEAM)
    m.update(lo=lo, hi=hi, regions=regions)
    persist(file(k, "band.json"), m)
    return m


def slice_power(k, m, client):
    """Fetch one predetermined contiguous strip and verify length each time."""
    guard()
    lo, hi = m["lo"], m["hi"]
    begin = m["begin"] + lo * 8 * m["nt"]
    end = m["begin"] + hi * 8 * m["nt"]
    if not 0 <= begin < end <= m["file_bytes"] or end - begin > BEAM:
        raise ValueError("outside interval")
    body = bytearray()
    for x in range(begin, end, CHUNK):
        size, b = client.read(m["name"], x, min(x + CHUNK, end) - 1)
        if size != m["file_bytes"]:
            raise ValueError("size changed")
        body.extend(b)
    if len(body) != end - begin:
        raise ValueError("short power array")
    try:
        p = prepare(k, m, lo, hi, body)
    except ValueError as exc:
        if "too few valid channels" in str(exc):
            raise Declined("valid beam support")
        raise
    source = {int(a): int(b) for a, b in zip(m["id"], m["clocks"])}
    frames = np.array([source[int(i)] for i in p["line"]])
    drift = (frames - frames[0]) * 2.56e-6 - (p["t"] - p["t"][0])
    if abs(drift).max() > 1.0e-6:
        raise Declined("clock disagreement")
    rec = dict(
        first=int(begin),
        stop=int(end),
        bytes=len(body),
        power=sha(body),
        retained=len(frames),
    )
    return p, frames, rec
