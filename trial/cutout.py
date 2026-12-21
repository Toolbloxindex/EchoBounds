"""Apply the development crop and retain unambiguous event and hardware clock checks."""

import h5py, json
from io import BytesIO
import numpy as np
from intake import sha
from subset import Access


def crop(event_id, b):
    with h5py.File(BytesIO(b), "r") as f:
        assert int(f.attrs["event_id"]) == event_id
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
            "event_id": event_id,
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


def info(name, event_id, meter):
    total, buf = meter.read(name, 0, 131071)
    with Access(meter, name, total, 131072) as src:
        src.cache[0] = buf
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
                clocks=t0["fpga_count"].astype(np.int64).tolist(),
                id=freq["id"].astype(int).tolist(),
                digest_freq=sha(freq.tobytes()),
                digest_clock=sha(t0.tobytes()),
            )
