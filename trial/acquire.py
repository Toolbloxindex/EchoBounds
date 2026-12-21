"""Read the coarse crop and beam inventory first. High-rate power uses bounded ranges."""

from common import (
    BLOCK,
    COARSE_MAX,
    BEAM,
    CEILING,
    IDS,
    charge,
    meter_total,
    guard,
    sha,
    file,
    pack,
    unpack,
    persist,
)
import json, time
import requests, numpy as np
from intake import BASE
from subset import Meter
from parameters import params
from power import select, prepare
from cutout import crop, info


class Declined(Exception):
    """Prespecified coverage gap. Record the reason and continue."""


class Absent(Exception):
    """Missing file in the public archive."""


class Bounded(Meter):
    def __init__(self):
        super().__init__(max(0, CEILING - meter_total()))

    def read(self, name, lo, hi):
        if not any(name == f"{k}_{eid}_beamformed.h5" for k, eid in IDS.items()):
            raise ValueError("outside confirmation set")
        if not 0 <= lo <= hi or hi - lo >= BLOCK:
            raise ValueError("invalid range")
        guard()
        for attempt in range(3):
            charge(hi - lo + 1, f"{name} {lo} {hi} try {attempt}")
            try:
                return super().read(name, lo, hi)
            except (OSError, requests.RequestException) as exc:
                if "404" in str(exc):
                    raise Absent("beam archive 404") from None
                if attempt == 2:
                    raise
                time.sleep(2 ** (attempt + 1))


def retrieve(k, client):
    if k not in IDS:
        raise ValueError("outside allocation")
    url = BASE + k + "_stokesi_dynamic_spectrum.h5"
    raw = bytearray()
    for attempt in range(3):
        if meter_total() + COARSE_MAX > CEILING:
            raise RuntimeError("traffic reserve")
        raw.clear()
        guard()
        try:
            with client.s.get(url, timeout=(15, 80), stream=True) as resp:
                if resp.status_code == 404:
                    raise Absent("coarse file 404")
                if resp.status_code != 200:
                    raise OSError("coarse HTTP " + str(resp.status_code))
                if int(resp.headers.get("Content-Length", 0)) > COARSE_MAX:
                    raise Declined("large coarse file")
                for piece in resp.iter_content(131072):
                    raw.extend(piece)
                    if len(raw) > COARSE_MAX:
                        raise Declined("large coarse stream")
            if raw[:8] != b"\x89HDF\r\n\x1a\n":
                raise ValueError("unexpected format")
            return raw
        except (OSError, requests.RequestException):
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))
        finally:
            charge(len(raw), f"{k} coarse try {attempt}")


def design_inputs(k, client):
    if file(k, "coarse.json").exists():
        m = json.loads(file(k, "coarse.json").read_bytes())
        return unpack(file(k, "coarse.npz"), m["arrays"]), m
    raw = retrieve(k, client)
    z, meta = crop(IDS[k], raw)
    if z is None:
        raise Declined("coarse " + meta["reason"])
    par = params(raw)["model"]
    assert np.isfinite(z["fit"]).all()
    m = dict(
        digest=sha(raw),
        size=len(raw),
        arrays=pack(file(k, "coarse.npz"), z),
        obs=meta,
        params=par,
    )
    persist(file(k, "coarse.json"), m)
    return z, m


def inventory(k, z, client):
    if file(k, "beam.json").exists():
        return json.loads(file(k, "beam.json").read_bytes())
    name = f"{k}_{IDS[k]}_beamformed.h5"
    m = info(name, IDS[k], client)
    if min(m["rows"], BEAM // (8 * m["nt"])) < 16:
        raise Declined("sparse beam support")
    lo, hi = select(m, z, BEAM)
    m.update(lo=lo, hi=hi)
    persist(file(k, "beam.json"), m)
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
    for x in range(begin, end, BLOCK):
        size, b = client.read(m["name"], x, min(x + BLOCK, end) - 1)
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
