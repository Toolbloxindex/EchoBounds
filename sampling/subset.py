"""Bounded read-only HTTP range access to public beamformed HDF5 datasets."""

from io import RawIOBase
import re, requests
from inventory import BASE
import h5py
import numpy as np


class Meter:
    def __init__(self, total):
        self.total = total
        self.bytes = 0
        self.requests = 0
        self.s = requests.Session()
        self.s.headers.update({"Accept-Encoding": "identity"})

    def read(self, name, lo, hi):
        if not re.fullmatch(r"FRB[0-9]{8}[A-Z]_[0-9]{6,12}_beamformed.h5", name):
            raise ValueError("Check file name")
        if not 0 <= lo <= hi or self.bytes + hi - lo + 1 > self.total:
            raise OSError("read limit")
        self.requests += 1
        with self.s.get(
            BASE + name,
            headers={"Range": f"bytes={lo}-{hi}"},
            stream=True,
            timeout=(15, 60),
        ) as r:
            if r.status_code != 206:
                raise OSError(("public byte range", r.status_code))
            match = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", "")
            )
            if not match or int(match[1]) != lo or int(match[2]) != hi:
                raise OSError("Content-Range")
            self.bytes += hi - lo + 1
            buf = r.raw.read(hi - lo + 1)
            if len(buf) != hi - lo + 1:
                raise OSError("incomplete range")
            return int(match[3]), buf


class Access(RawIOBase):
    def __init__(self, meter, name, size, block=262144):
        super().__init__()
        self.name = name
        self.meter = meter
        self.n = size
        self.pos = 0
        self.cache = {}
        self.block = block

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.n)[whence] + offset
        if self.pos < 0:
            raise OSError("negative")
        return self.pos

    def readinto(self, b):
        start = self.pos
        stop = min(start + len(b), self.n)
        while self.pos < stop:
            ix = self.pos // self.block
            lo = ix * self.block
            hi = min(lo + self.block, self.n)
            if ix not in self.cache:
                size, buf = self.meter.read(self.name, lo, hi - 1)
                if self.n != size:
                    raise OSError("size changed")
                self.cache[ix] = buf
            upto = min(stop, hi)
            b[self.pos - start : upto - start] = self.cache[ix][
                self.pos - lo : upto - lo
            ]
            self.pos = upto
        return self.pos - start


def inspect():
    m = Meter(6_000_000)
    examples = [
        ("FRB20181231C_24366209_beamformed.h5", 150790912),
        ("FRB20181213A_22310619_beamformed.h5", 1633179732),
    ]
    for name, size in examples:
        with Access(m, name, size) as inp, h5py.File(inp, "r") as f:
            print(name, list(f), m.requests, m.bytes, flush=True)
            for k in ("tiedbeam_power", "tiedbeam_baseband", "time0", "index_map/freq"):
                d = f[k]
                print(
                    k,
                    d.shape,
                    str(d.dtype)[:180],
                    d.compression,
                    d.chunks,
                    d.id.get_storage_size(),
                    d.id.get_offset(),
                    flush=True,
                )
            print("dt", f.attrs.get("delta_time"), m.requests, m.bytes)
            d = f["tiedbeam_power"]
            if d.chunks:
                print(
                    "data chunk",
                    d.id.get_chunk_info(0),
                    d.id.get_num_chunks(),
                    flush=True,
                )
        print("Read", m.requests, m.bytes, flush=True)


if __name__ == "__main__":
    inspect()
