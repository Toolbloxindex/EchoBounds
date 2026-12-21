"""Post-lock redaction audit. Exclude every power byte from metadata HTTP requests.

The unmodified trial uses aligned block reads. Alignment can fetch adjacent bytes.
Here the public dataset's physical offset and length are the only hints permitted.
"""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "trial"))
from common import IDS, PROJECT, CACHE, file, unpack, sha, persist, guard, verify, stamp
from forecast import verify_forecasts, design
from power import select
from subset import Access, Meter
import cutout
import requests, json, argparse, time, numpy as np

ROOT = CACHE.parent / "erasure"
CHARGE = ROOT / "meter.jsonl"
OUTPUT = HERE / "replay.json"
LIMIT = 96_000_000


def prior():
    if not CHARGE.exists():
        return 0
    return sum(int(json.loads(t)["count"]) for t in CHARGE.read_text().splitlines())


def call(m, name, left, right, total):
    if left >= right:
        return b""
    guard()
    assert 0 <= left < right <= total and right - left <= 131072
    for attempt in range(3):
        if prior() + right - left > LIMIT:
            raise ValueError("metadata audit cap")
        with CHARGE.open("a", encoding="utf-8", newline="\n") as f:
            f.write(
                json.dumps(
                    dict(
                        utc=stamp(),
                        name=name,
                        left=left,
                        right=right,
                        count=right - left,
                    )
                )
                + "\n"
            )
        try:
            n, raw = m.read(name, left, right - 1)
            assert n == total and len(raw) == right - left
            return raw
        except (OSError, requests.RequestException):
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))


class Excluded:
    def __init__(self, k, m, client):
        self.k = k
        self.client = client
        self.first = int(m["begin"])
        self.last = self.first + 8 * int(m["nt"]) * int(m["rows"])
        self.length = int(m["file_bytes"])
        assert 0 < self.first < self.last <= self.length
        self.name = f"{k}_{IDS[k]}_beamformed.h5"
        self.blocks = []
        self.pieces = []
        self.protected = 0

    def read(self, name, lo, hi):
        assert (
            self.name == name and 0 <= lo <= hi < self.length and hi - lo + 1 <= 131072
        )
        z = bytearray(hi - lo + 1)
        self.blocks.append([lo, hi + 1])
        self.protected += max(0, min(self.last, hi + 1) - max(self.first, lo))
        # Non-power portions only. The missing region stays full of zeros.
        for a, b in [(lo, min(hi + 1, self.first)), (max(self.last, lo), hi + 1)]:
            if a >= b:
                continue
            assert b <= self.first or a >= self.last
            p = ROOT / f"{self.k}.{a}.{b}.bin"
            if not p.exists():
                if self.client is None:
                    raise FileNotFoundError("use --fetch for the audit")
                raw = call(self.client, name, a, b, self.length)
                tmp = p.with_suffix(".partial")
                tmp.write_bytes(raw)
                tmp.replace(p)
            piece = p.read_bytes()
            assert len(piece) == b - a
            z[a - lo : b - lo] = piece
            self.pieces.append([a, b, sha(piece)])
        return self.length, bytes(z)


class Guarded(Access):
    def readinto(self, b):
        start = self.pos
        finish = min(self.n, self.pos + len(b))
        if min(finish, self.meter.last) > max(start, self.meter.first):
            raise RuntimeError("HDF5 attempted to consume a power byte")
        return super().readinto(b)


def verify_one(k, client, original):
    receipt = json.loads(file(k, "forecast.json").read_bytes())
    assert receipt["ok"]
    assert receipt["predictions"] == original[k]["forecast"]["predictions"]
    doc = json.loads(file(k, "coarse.json").read_bytes())
    z = unpack(file(k, "coarse.npz"), doc["arrays"])
    assert doc["digest"] == receipt["source"]
    beam = json.loads(file(k, "beam.json").read_bytes())
    source = Excluded(k, beam, client)
    fresh = cutout.info(source.name, IDS[k], source)
    lo, hi = select(fresh, z, 144_000_000)
    assert [lo, hi] == receipt["range"]
    fresh.update(lo=lo, hi=hi)
    assert fresh == beam
    diagnostics, arrays = design(
        z, doc["params"], np.array(fresh["f"][lo:hi]), np.array(fresh["id"][lo:hi])
    )
    checks = {key: sha(val.tobytes()) for key, val in arrays.items()}
    assert checks == receipt["predictions"]
    assert json.loads(json.dumps(diagnostics)) == receipt["diagnostics"]
    return dict(
        blocks=len(source.blocks),
        omitted=source.protected,
        pieces=source.pieces,
        extent=[source.first, source.last],
        checksum_count=len(checks),
        combined=sha(json.dumps(checks, sort_keys=True).encode()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fetch", action="store_true")
    mode.add_argument("--check", action="store_true")
    cli = parser.parse_args()
    verify()
    ROOT.mkdir(exist_ok=True, parents=True)
    original = json.loads((PROJECT / "trial/receipts.json").read_bytes())
    lock = verify_forecasts()
    print("Working prediction receipts", lock, flush=True)
    cutout.Access = Guarded
    client = Meter(LIMIT) if cli.fetch else None
    evidence = {}
    for i, k in enumerate(IDS):
        v = verify_one(k, client, original["archive"])
        evidence[k] = v
        print(
            i + 1,
            k,
            v["checksum_count"],
            "exact matches",
            v["omitted"],
            "bytes omitted",
            prior(),
            "meter",
            flush=True,
        )
    result = dict(receipt=original["lock_hash"], events=evidence)
    if cli.fetch:
        persist(OUTPUT, result)
    else:
        assert result == json.loads(OUTPUT.read_bytes())
    print(
        len(evidence),
        "events",
        sum(t["checksum_count"] for t in evidence.values()),
        "predictions and diagnostics match",
        sum(t["omitted"] for t in evidence.values()),
        "excluded bytes",
        prior(),
        "traffic",
    )


if __name__ == "__main__":
    main()
