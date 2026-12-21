"""Fetch only the two named public CHIME/FRB Catalog 2 observations, never a full mirror."""

from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlparse
import argparse, hashlib, json
import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
RECORD = ROOT / "intake"
BASE = "https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/files/vault/AstroDataCitationDOI/CISTI.CANFAR/25.0066/data/dynamic_spectra/data/"
PUBLIC = {
    "FRB20190131D": {
        "event_id": 28860953,
        "lag_ms": 8.82,
        "ratio": 2.57,
        "low": 400.2,
        "high": 800.2,
        "s1": 58514.13021714749,
        "s2": 58514.13021724841,
    },
    "FRB20211115A": {
        "event_id": 197677129,
        "lag_ms": 6.86,
        "ratio": 1.77,
        "low": 400.2,
        "high": 565.5,
        "s1": 59533.52898703558,
        "s2": 59533.528987110745,
    },
}
TOTAL = 520000000
LIMIT = 260000000
H5 = b"\x89HDF\r\n\x1a\n"


def file_name(k):
    if k not in PUBLIC:
        raise ValueError("outside candidate set")
    return k + "_stokesi_dynamic_spectrum.h5"


def raw(k):
    return CACHE / file_name(k)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect(k, pinned=True):
    p = raw(k)
    with p.open("rb") as f:
        assert f.read(8) == H5
    info = dict(
        filename=file_name(k),
        bytes=p.stat().st_size,
        sha256=sha(p),
        event=PUBLIC[k]["event_id"],
        source=BASE + file_name(k),
    )
    assert 4000 <= info["bytes"] <= LIMIT
    if pinned:
        ref = json.loads((RECORD / (k + ".json")).read_bytes())
        assert all(ref[t] == v for t, v in info.items()), "archive changed"
    return info


def fetch(k, session):
    path = raw(k)
    pin = RECORD / (k + ".json")
    if path.exists():
        print("Cached", inspect(k))
        return 0
    temp = path.with_suffix(".part")
    if temp.exists():
        raise RuntimeError(
            "Partial download retained for accounting. Check the log before removing the .part file."
        )
    u = BASE + file_name(k)
    with session.get(u, stream=True, timeout=(15, 65), allow_redirects=True) as resp:
        print(
            k,
            resp.status_code,
            resp.headers.get("content-type", ""),
            resp.headers.get("content-length", "unknown"),
            flush=True,
        )
        resp.raise_for_status()
        assert resp.status_code == 200 and urlparse(resp.url).scheme == "https"
        if int(resp.headers.get("content-length", 0)) > LIMIT:
            raise ValueError("oversize")
        count = 0
        with temp.open("xb") as f:
            for chunk in resp.iter_content(128 * 1024):
                if not count and chunk[:8] != H5:
                    raise ValueError("not HDF5")
                count += len(chunk)
                if count > LIMIT:
                    raise ValueError("oversize")
                f.write(chunk)
    if pin.exists():
        ref = json.loads(pin.read_bytes())
        if ref["bytes"] != count or ref["sha256"] != sha(temp):
            raise RuntimeError("retained digest mismatch")
    temp.rename(path)
    rec = inspect(k, False)
    if not pin.exists():
        info = dict(
            rec,
            received_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            doi="10.11570/25.0066",
        )
        with pin.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(info, f, sort_keys=True, indent=2)
            f.write("\n")
    print("Verified", inspect(k))
    return count


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("use assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.check:
        for k in PUBLIC:
            print(inspect(k))
    else:
        CACHE.mkdir(exist_ok=True)
        RECORD.mkdir(exist_ok=True)
        s = requests.Session()
        s.headers.update(
            {
                "User-Agent": "EchoBounds/0.1 (public CHIME research replay)",
                "Accept-Encoding": "identity",
            }
        )
        count = 0
        failures = []
        for k in PUBLIC:
            try:
                count += fetch(k, s)
            except requests.RequestException as err:
                print(
                    k,
                    type(err).__name__,
                    getattr(err.response, "status_code", None),
                    flush=True,
                )
                failures.append(k)
        assert count <= TOTAL
        print("Downloaded", count, "bytes")
        if failures:
            raise SystemExit("unavailable " + str(failures))
