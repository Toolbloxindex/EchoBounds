"""Read the two actual CHIME dynamic spectra using an invariant channel mask."""

from fractions import Fraction
import numpy as np
import h5py
from fetch import raw, PUBLIC, inspect

TICK = Fraction("0.98304")
N = 162
CROP = slice(60, 102)
OFF = np.r_[0:56, 106:162]


def records(k):
    info = inspect(k)
    with h5py.File(raw(k), "r") as f:
        params = PUBLIC[k]
        freqs = f["index_map/freqs"][:]
        times = f["index_map/times"][:]
        data = f["data"][:]
        flagged = f["flag"][:]
        good = f["good_freq"][:]
        assert int(f.attrs["event_id"]) == info["event"]
        assert bool(f.attrs["is_dedispersed"])
        assert data.shape == flagged.shape == (16384, N) and times.shape == (N,)
        assert np.all(np.diff(freqs) > 0) and np.allclose(
            1000 * np.diff(times), float(TICK), rtol=0, atol=2e-6
        )
        assert good.dtype == flagged.dtype == np.bool_
        center = float(f.attrs["center_time"])
        assert abs(times[N // 2] - center) * 1000 < 2.0
        # The input order already follows increasing native frequency.
        band = (freqs >= params["low"]) & (freqs <= params["high"])
        kept = good & band & np.all(flagged, axis=1) & np.all(np.isfinite(data), axis=1)
        assert kept.sum() >= 1000
        summary = {
            "band": int(band.sum()),
            "good_in_band": int((band & good).sum()),
            "retained": int(kept.sum()),
            "dt_ms": float(TICK),
            "dm": float(f.attrs["dm_incoherent"]),
            "first_MHz": float(freqs[kept].min()),
            "last_MHz": float(freqs[kept].max()),
            "center_sample": float(1e3 * (times[N // 2] - center) / float(TICK)),
        }
        return dict(
            indices=np.flatnonzero(kept),
            f=freqs[kept],
            t=1000 * (times - center),
            y=data[kept].astype(np.float64),
            metadata=summary,
        )


def split(k, arr):
    return {
        "stripe64": (arr["indices"] // 64) % 2 == 0,
        "stripe256": (arr["indices"] // 256) % 2 == 0,
        "halves": arr["f"] < (PUBLIC[k]["low"] + PUBLIC[k]["high"]) / 2,
    }


def profile(y):
    avg = y.mean(0)
    off = avg[OFF]
    s = off.std(ddof=1)
    assert np.isfinite(s) and s > 0
    z = (avg - off.mean()) / s
    a, b = np.split(z[OFF], 2)
    raw = int(np.argmax(z[CROP]))
    return z, dict(
        n=int(y.shape[0]),
        baseline=float(off.mean()),
        off_sigma=float(s),
        drift=float((a.mean() - b.mean()) * np.sqrt(a.size / 2)),
        lag1=float((a[1:] @ a[:-1] + b[1:] @ b[:-1]) / (a.size + b.size - 2)),
        off_peak=float(np.abs(z[OFF]).max()),
        peak=float(z[CROP][raw]),
        peak_i=raw + CROP.start,
    )
