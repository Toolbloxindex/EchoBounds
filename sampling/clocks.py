"""Check timing anchors before considering absolute validation."""

import json
import h5py
import numpy as np
from subset import Access
from intake import CACHE, sha, HERE
from power import Bounded
from parameters import KEYS


def clockmeta(meter, k):
    log = json.loads((HERE / "beam" / (k + ".json")).read_bytes())
    name = log["name"]
    with Access(meter, name, log["file_bytes"], block=131072) as src:
        with h5py.File(src, "r") as f:
            time0 = f["time0"][:]
            freq = f["index_map/freq"][:]
            assert sha(time0.tobytes()) == log["digest_clock"]
            assert sha(freq.tobytes()) == log["digest_freq"]
            print(
                k,
                list(f.attrs),
                list(f["tiedbeam_power"].attrs),
                time0.dtype,
                time0[0],
                flush=True,
            )
            return time0, freq


if __name__ == "__main__":
    import sys

    m = Bounded()
    m.total = min(m.total, 12_000_000)
    out = CACHE / "clock"
    out.mkdir(exist_ok=True)
    for k in KEYS if "--all" in sys.argv else KEYS[:1]:
        fn = out / (k + ".npz")
        if fn.exists():
            continue
        t, f = clockmeta(m, k)
        with fn.open("xb") as fd:
            np.savez(fd, time0=t, freq=f)
        print(k, m.bytes)
