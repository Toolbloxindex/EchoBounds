"""Read the documented structure without traversing unrelated archive members."""

import h5py
import numpy as np
from fetch import raw, PUBLIC, inspect


def inventory(k):
    inspect(k)
    with h5py.File(raw(k), "r") as f:
        print(k, "groups", list(f.keys()), "attributes", list(f.attrs.keys()))
        for name in [
            "center_time",
            "ref_freq",
            "dm",
            "base_time",
            "dt",
            "time_resolution",
            "burst_parameters_json",
        ]:
            if name in f.attrs:
                print("attribute", name, str(f.attrs[name])[:550])
        for name in [
            "data",
            "model",
            "flag",
            "good_freq",
            "times",
            "index_map/times",
            "index_map/freqs",
            "index_map/times_unix",
            "calibration/good_freq",
        ]:
            if name not in f:
                continue
            d = f[name]
            print(name, d.shape, d.dtype, str(d.attrs.get("description", ""))[:300])
            if d.ndim == 1 and d.dtype.kind in "bifu":
                a = d[:]
                print(k, name, a[:2], a[-2:], np.nanmin(a), np.nanmax(a))
            if name in ("flag", "good_freq") and d.dtype.kind in "bifu":
                a = d[:]
                m, r = np.unique(a, return_counts=True)
                print(list(zip(m[:12].tolist(), r[:12].tolist())))


if __name__ == "__main__":
    for key in PUBLIC:
        inventory(key)
