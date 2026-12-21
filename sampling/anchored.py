"""Clock-anchored development analysis. No shift parameters or reference-based windows."""

import json, argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d
from parameters import KEYS as DIRECT
from intake import HERE, CACHE, read, record_path, sha
from predict import coverage, fine_frequencies, FORECAST, open_prediction, STEP_MS, R
from power import load_power
from study import robust, peak, filtered, upsample, FINE, quant
from strong import native

# 2.56 us per FPGA frame, 384 frames per intensity tick, 12 per fine bin.
NF = 2 * R
SIZE = 48 * NF
TIME = (np.arange(SIZE) + 0.5 - 24.5 * NF) * FINE
METHODS = [
    "timed",
    "blind",
    "catalog",
    "fluence_scaled",
    "spectrum_scaled",
    "positive_60",
    "staggered",
    "scramble",
    "reverse",
    "noise",
]


def centers(z, meta):
    base = float(meta["absolute_center"])
    # The catalog array uses the center of the tick on the reference-frequency axis.
    mid = 0.5 * (z["delay"].min() + z["delay"].max())
    return base, mid


def clock_bins(fpga, frequency, dm, dmc, ref, center):
    # The high-rate stream is independently clocked to the same hardware count.
    physical = fpga.astype(float) * 2.56e-6
    elapsed = dmc * dm * (frequency**-2.0 - ref**-2.0)
    offset = (physical - center - elapsed) / (FINE / 1.0e3) + 24.5 * NF
    return offset


def read_clocks(k, p):
    meta = json.loads((HERE / "beam" / (k + ".json")).read_bytes())
    with np.load(CACHE / "clock" / (k + ".npz"), allow_pickle=False) as m:
        freq, t = m["freq"], m["time0"]
    for key, v in [("freq", freq), ("clock", t)]:
        assert sha(v.tobytes()) == meta["digest_" + key]
    return counts(freq, t, p)


def counts(freq, t, p):
    indices = {int(x): j for j, x in enumerate(freq["id"])}
    ix = [indices[int(x)] for x in p["line"]]
    assert np.array_equal(freq["centre"][ix], p["f"])
    frame = t["fpga_count"][ix].astype(np.int64)
    drift = (frame - frame[0]) * 2.56e-6 - (p["t"] - p["t"][0])
    if np.max(abs(drift)) > 1.0e-6:
        raise ValueError("inconsistent clocks")
    return frame


def physical_reference(p, frame, z, meta, include=None):
    base, mid = centers(z, meta)
    offset = clock_bins(frame, p["f"], z["dm"], z["dmc"], z["ref"], base + mid)
    # Each first 12-frame block has center t0+(12/2)*2.56 us on the bin-edge convention.
    # The target grid also uses a half-bin offset.
    raw = p["power"].astype(float)
    a = np.nanmedian(raw, axis=1)
    b = 1.4826 * np.nanmedian(abs(raw - a[:, None]), axis=1)
    good = np.isfinite(a + b) & (b > 1.0e-12) & (a > 0)
    rel = b[good] / a[good]
    med = np.median(rel)
    good[good] = (rel < 3.0 * med) & (rel > med / 3.0)
    if include is not None:
        good &= include
    total = int(good.sum())
    if total < 10:
        raise ValueError("few channels")
    out = np.zeros(SIZE)
    num = np.zeros(SIZE, int)
    for j in np.flatnonzero(good):
        x = (raw[j] - a[j]) / b[j]
        ix = np.arange(SIZE) - int(round(offset[j]))
        live = (ix >= 0) & (ix < len(x))
        v = np.where(live, x[ix.clip(0, len(x) - 1)], np.nan)
        ok = np.isfinite(v)
        num += ok
        out[ok] += v[ok]
    mask = 2 * num >= total
    if mask.sum() < 512:
        raise ValueError("clock overlap")
    y = out / np.sqrt(np.maximum(num, 1))
    # Robust offset and scale from the complete registered 48-bin window.
    m, b = robust(y[mask])
    y = np.where(mask, (y - m) / b, 0.0)
    sc, j, w = peak(y, mask)
    return (
        y,
        mask,
        dict(
            channels=total,
            valid=int(mask.sum()),
            snr=sc,
            peak_ms=float((j + 0.5 - 24.5 * NF) * FINE),
            width=w,
        ),
    )


def parametric(z, par, mask):
    # The native routine's time origin is index_map/times[central_index].
    # Shift component centers to the identical group-grid origin used by the network.
    zz = dict(z)
    zz["peak"] = z["peak"] - 500.0 * (z["delay"].min() + z["delay"].max())
    return native(zz, par, mask)


def aligned_loss(y, valid, preds, sigma=0.10):
    mask = valid & (abs(TIME) < 16 * STEP_MS)
    target = filtered(y, valid, sigma)[mask]
    t2 = target @ target
    result = {}
    if t2 < 1.0e-12:
        raise ValueError("empty record")
    for key, v in preds.items():
        p = gaussian_filter1d(upsample(v), sigma / FINE, mode="constant")[mask]
        amplitude = max(0.0, p @ target) / max(p @ p, 1e-14)
        residual = target - amplitude * p
        result[key] = float((residual @ residual) / t2)
    return result


def panel():
    doc = json.loads(FORECAST.read_bytes())
    rows = {}
    for k in DIRECT:
        z = read(k)
        meta = json.loads(record_path(k).read_bytes())["metadata"]
        p = load_power(k)
        frame = read_clocks(k, p)
        sig, valid, stats = physical_reference(p, frame, z, meta)
        mask = coverage(z, fine_frequencies(k))
        par = json.loads((CACHE / "parameters" / (k + ".json")).read_bytes())["model"]
        preds = open_prediction(k + "_matched", doc)
        preds.update(parametric(z, par, mask))
        v = aligned_loss(sig, valid, preds)
        print(
            k,
            round(stats["snr"], 1),
            round(stats["peak_ms"], 3),
            [round(v[m], 4) for m in METHODS[:6]],
        )
        rows[k] = dict(
            diagnostics=stats,
            primary=v,
            strict=aligned_loss(sig, valid, preds, 0.05),
            broad=aligned_loss(sig, valid, preds, 0.20),
        )
    return rows


def analyze(rows, mode="primary"):
    keys = list(next(iter(rows.values()))[mode])
    loss = np.array([[r[mode][k] for k in keys] for r in rows.values()])
    avg = dict(zip(keys, loss.mean(0).tolist()))
    gain = {}
    ix = np.random.default_rng(202612).integers(len(rows), size=(10000, len(rows)))
    for k in ("blind", "catalog", "spectrum_scaled", "scramble"):
        c, t = loss[:, keys.index(k)], loss[:, keys.index("timed")]
        gain[k] = dict(
            wins=int((t < c).sum()),
            relative=float(1 - t.mean() / c.mean()),
            boot=quant(1 - t[ix].mean(1) / c[ix].mean(1)),
        )
    print(
        mode, [(k, round(v, 5)) for k, v in sorted(avg.items(), key=lambda x: x[1])[:8]]
    )
    return dict(mean=avg, gains=gain)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    rows = panel()
    summary = {k: analyze(rows, k) for k in ("primary", "strict", "broad")}
    print(summary["primary"]["gains"])
    payload = (
        json.dumps(
            dict(rows=rows, summary=summary), sort_keys=True, allow_nan=False, indent=2
        )
        + "\n"
    )
    path = HERE / "unaligned.json"
    if a.check:
        assert path.read_text() == payload
    else:
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(payload)


if __name__ == "__main__":
    main()
