"""Direct waveform comparisons and the separate component screen. No training."""

import argparse, json
from predict import (
    np,
    gaussian_filter1d,
    DIRECT,
    STEP_MS,
    R,
    KEYS,
    BLIND,
    AWARE,
    FORECAST,
    CACHE,
    HERE,
    hashfile,
    proof,
    open_prediction,
    predict,
    NAMES,
)
from power import load_power
from scipy.stats import rankdata

REPORT = HERE / "comparison.json"
LABELS = "https://assets.chime-frb.ca/catalogs/basecat1/releases/2024v1/data/basecat1_catalog.json"
SIGNED = "499b5f13e6fd1ece31e67c21c12b54c5ef4eab7b5b3c0db2a48c7ca8cd91c9e4"
TIMES = np.arange(-16 * 32, 16 * 32, dtype=int)
FINE = STEP_MS / 32  # 30.72 us


def get_labels():
    alt = HERE.parents[1] / "Research-Scout/cache/bbcLabels.txt"
    file = alt if alt.is_file() else CACHE / "counts.json"
    if not file.exists():
        raise FileNotFoundError("run --labels first")
    assert hashfile(file) == SIGNED
    data = json.loads(file.read_bytes())
    # No later power data or labels are included in this analysis.
    out = {}
    for d in data:
        if d["tns_name"] not in NAMES:
            continue
        k = d["tns_name"]
        if k in out:
            raise ValueError("duplicate label")
        raw = d.get("Num_comps")
        n = int(float(raw)) if raw not in (None, "", "--", "-", "nan") else 0
        if n > 0:
            out[k] = n
    return out


def acquire():
    from urllib.request import urlopen
    from hashlib import sha256

    file = CACHE / "counts.json"
    if file.exists():
        assert hashfile(file) == SIGNED
        return
    with urlopen(LABELS, timeout=60) as r:
        if not r.url.startswith("https://"):
            raise ValueError()
        data = r.read(3_000_000)
    if sha256(data).hexdigest() != SIGNED:
        raise ValueError("changed catalog")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data)


def start_shifts(z, dm):
    f = z["f"]
    elapsed = dm / 2.41e-4 * (f**-2 - f.max() ** -2)
    s = (z["t"] - elapsed) / float(z["dt"])
    return np.rint(s - np.median(s)).astype(int)


def robust(x):
    center = np.nanmedian(x)
    spread = 1.4826 * np.nanmedian(np.abs(x - center))
    return center, max(float(spread), 1.0e-12)


def stack(z, dm):
    """Integer offsets on the fine grid. Missing data and wrapped ends stay masked."""
    y = z["power"].astype(float)
    shifts = start_shifts(z, dm)
    assert abs(float(z["dt"]) * 1e3 - FINE) < 1.0e-7
    a = np.nanmedian(y, axis=1)
    b = 1.4826 * np.nanmedian(np.abs(y - a[:, None]), axis=1)
    good = np.isfinite(a + b) & (b > 1.0e-12) & (a > 0)
    # Reject channels whose fractional scatter is extreme, e.g. squelched.
    rel = b[good] / a[good]
    med = np.median(rel)
    good[good] = (rel < 3.0 * med) & (rel > med / 3.0)
    y = (y[good] - a[good, None]) / b[good, None]
    shifts = shifts[good]
    total, n = y.shape
    if total < 12:
        raise ValueError("too few high-rate channels")
    out = np.zeros(n)
    num = np.zeros(n, dtype=int)
    for yi, d in zip(y, shifts):
        # Source bin j moves to j+d. Never use a wrapped sample.
        if abs(d) >= n:
            continue
        v = yi[max(0, -d) : min(n, n - d)]
        sl = slice(max(0, d), min(n, n + d))
        out[sl] += np.nan_to_num(v)
        num[sl] += np.isfinite(v)
    y = out / np.sqrt(np.maximum(num, 1))
    ok = 2 * num >= total
    if ok.sum() < len(TIMES) * 0.75:
        raise ValueError("short fine reference")
    m, b = robust(y[ok])
    signal = (y - m) / b
    return (
        np.where(ok, signal, 0.0),
        ok,
        dict(
            channels=total,
            retained=len(good),
            max_shift=int(max(abs(shifts))),
            n=n,
            accepted=int(ok.sum()),
            dm=float(dm),
        ),
    )


def peak(y, ok):
    """Find a contiguous high-SNR boxcar. Return center rounded to half a bin."""
    a = np.r_[0.0, np.cumsum(np.where(ok, y, 0.0))]
    n = np.r_[0, np.cumsum(ok)]
    best = (-np.inf, 0, 0)
    for size in (3, 6, 12, 24, 48, 96, 192, 384):
        if size > len(y):
            continue
        count = n[size:] - n[:-size]
        z = (a[size:] - a[:-size]) / np.sqrt(np.maximum(count, 1))
        z[count < 0.875 * size] = -np.inf
        i = int(np.argmax(z))
        if z[i] > best[0]:
            best = (float(z[i]), i + (size - 1) / 2, size)
    return best


def filtered(y, ok, width):
    """Gaussian smoothing, excluding unavailable samples from both sums."""
    sigma = width / FINE
    val = gaussian_filter1d(y * ok, sigma, mode="constant")
    weight = gaussian_filter1d(ok.astype(float), sigma, mode="constant")
    return val / np.maximum(weight, 0.001)


def centered(y, ok):
    snr, c, w = peak(y, ok)
    # Use integer lag thereafter. Rounding fixes the half-grid tie once per waveform.
    c = int(round(c))
    ids = TIMES + c
    live = (ids >= 0) & (ids < len(y))
    ids = np.clip(ids, 0, len(y) - 1)
    mask = ok[ids] & live
    return dict(snr=snr, center=c, width=w, fraction=float(mask.mean())), ids, mask


def upsample(q):
    n = len(q)
    # Model values sit at bin centers. The additional factor two aligns the grids.
    return np.interp((np.arange(2 * n) + 0.5) / 2 - 0.5, np.arange(n), q, 0.0, 0.0)


def compare(ref, mask, p, center, width):
    """Optimize one lag and a nonnegative amplitude using exactly the common mask."""
    y = ref[mask]
    lags = np.arange(-64, 65)
    a = filtered(p, np.ones(len(p), bool), width)
    i = TIMES[mask][None, :] + center + lags[:, None]
    x = np.where((i >= 0) & (i < len(a)), a[i.clip(0, len(a) - 1)], 0.0)
    xy = x @ y
    xx = np.square(x).sum(1)
    yy = max(1e-16, y @ y)
    cos2 = np.maximum(0.0, xy) ** 2 / np.maximum(1e-24, xx * yy)
    j = int(cos2.argmax())
    return dict(
        loss=float(np.clip(1 - cos2[j], 0.0, 1.0)),
        lag=int(lags[j]),
        scale=float(max(0.0, xy[j]) / max(1e-20, xx[j])),
        center=int(center),
    )


def evaluate(signal, ok, curves, width):
    meta, ids, mask = centered(signal, ok)
    if meta["snr"] < 6 or meta["fraction"] < 0.75:
        return dict(detection=meta, results={})
    ref = filtered(signal, ok, width)[ids]
    results = {}
    for tag, q in curves.items():
        p = upsample(q)
        center = int(round(peak(p, np.ones(len(p), bool))[1]))
        results[tag] = compare(ref, mask, p, center, width)
    return dict(detection=meta, results=results)


def quant(v):
    return [float(x) for x in np.quantile(v, [0.025, 0.5, 0.975])]


def totals(records):
    good = [k for k, r in records.items() if r["results"]]
    if len(good) < 2:
        return dict(n=len(good), usable=good)
    a = np.array([[records[k]["results"][m]["loss"] for m in KEYS] for k in good])
    n = len(good)
    means = {m: float(e) for m, e in zip(KEYS, a.mean(0))}
    out = dict(usable=good, n=n, mean=means)
    ix = np.random.default_rng(97416).integers(n, size=(10000, n))
    samples = a[ix, :].mean(1)
    loo = (a.sum(0) - a) / (n - 1)
    for name, pool in [("blind", BLIND), ("aware", AWARE)]:
        pick = min(pool, key=means.get)
        ids = [KEYS.index(m) for m in pool]

        def contrast(v, reselect):
            denominator = v[:, ids].min(1) if reselect else v[:, KEYS.index(pick)]
            return 1 - v[:, 0] / np.maximum(denominator, 1e-10)

        leave = contrast(loo, True)
        out[name] = dict(
            baseline=pick,
            gain=1 - means["timed"] / max(1e-10, means[pick]),
            wins=int((a[:, 0] < a[:, KEYS.index(pick)]).sum()),
            median_delta=float(np.median(a[:, KEYS.index(pick)] - a[:, 0])),
            bootstrap_fixed=quant(contrast(samples, False)),
            bootstrap_reselected=quant(contrast(samples, True)),
            omit_min=float(min(leave)),
            omit_max=float(max(leave)),
        )
    return out


def components(r):
    labels = get_labels()
    data = {
        k: dict(fine=labels[k], coarse=v["coarse"], scores=v["prominence"])
        for k, v in r.items()
        if k in labels
    }
    pos = np.array([v["fine"] > 1 for v in data.values()])
    p = int(pos.sum())
    q = len(pos) - p
    if not p * q:
        return dict(per_burst=data, n=len(data), multi=p)
    rng = np.random.default_rng(39128)
    rows = rng.integers(p, size=(10000, p))
    cols = rng.integers(q, size=(10000, q))
    auc = {}
    reps = {}
    leaves = {}
    for m in ("coarse",) + KEYS:
        x = np.array(
            [v["coarse"] if m == "coarse" else v["scores"][m] for v in data.values()]
        )
        d = x[pos, None] - x[None, ~pos]
        pairs = (d > 0) + 0.5 * (d == 0)
        auc[m] = float(pairs.mean())
        assert (
            abs(auc[m] - (rankdata(x)[pos].sum() - p * (p + 1) / 2) / (p * q)) < 1e-10
        )
        reps[m] = pairs[rows[:, :, None], cols[:, None, :]].mean((1, 2))
        if min(p, q) > 1:
            leaves[m] = np.concatenate(
                [
                    (pairs.sum() - pairs.sum(i)) / (pairs.size - pairs.shape[i])
                    for i in [0, 1]
                ]
            )
    gain = auc["timed"] - auc["coarse"]
    result = dict(
        per_burst=data,
        n=len(data),
        multi=p,
        auc=auc,
        gain=gain,
        auc_boot=quant(reps["timed"]),
        delta_boot=quant(reps["timed"] - reps["coarse"]),
    )
    if leaves:
        m = leaves["timed"] - leaves["coarse"]
        result["gain_omit_one"] = [float(min(m)), float(max(m))]
    return result


def analyze():
    book = json.loads(FORECAST.read_bytes())
    assert book["files"] == proof()
    forecasts = book["predictions"]
    groups = {}
    for k in DIRECT:
        name = k + "_matched"
        curves = open_prediction(name, book)
        z = load_power(k)
        for tag, dm in [("coherent", z["dm"]), ("coarse", forecasts[name]["dm"])]:
            try:
                y, ok, stats = stack(z, dm)
            except ValueError as exc:
                print(k, tag, "excluded", str(exc))
                for width in (0.10, 0.05, 0.20):
                    groups.setdefault(f"{tag}_{width:.2f}", {})[k] = dict(
                        error=str(exc), results={}
                    )
                continue
            for width in (0.10, 0.05, 0.20):
                v = evaluate(y, ok, curves, width)
                key = f"{tag}_{width:.2f}"
                groups.setdefault(key, {})[k] = dict(**stats, **v)
    summaries = {g: totals(r) for g, r in groups.items()}
    for key, v in summaries.items():
        print(
            key,
            v["n"],
            [
                (i, v[i]["baseline"], round(v[i]["gain"], 5), v[i]["wins"])
                for i in ("blind", "aware")
                if i in v
            ],
        )
    coarse = components(forecasts)
    print("components", coarse["n"], coarse["multi"], coarse.get("auc"))
    v = summaries["coherent_0.10"]
    for k, r in groups["coherent_0.10"].items():
        if r["results"]:
            print(
                k,
                r["channels"],
                "SNR",
                round(r["detection"]["snr"], 1),
                "losses",
                [
                    (m, round(r["results"][m]["loss"], 4))
                    for m in (
                        "timed",
                        v["blind"]["baseline"],
                        v["aware"]["baseline"],
                        "scramble",
                        "reverse",
                    )
                ],
            )
        else:
            print(k, r.get("detection", r.get("error")))
    return dict(
        locked=hashfile(FORECAST),
        label_hash=SIGNED,
        by_event=groups,
        summaries=summaries,
        components=coarse,
    )


def format_report(out):
    def tidy(r):
        if isinstance(r, float):
            return round(r, 10)
        if isinstance(r, dict):
            return {k: tidy(v) for k, v in r.items()}
        if isinstance(r, list):
            return [tidy(v) for v in r]
        return r

    return (
        json.dumps(
            tidy(out), ensure_ascii=True, allow_nan=False, indent=2, sort_keys=True
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser()
    opt = parser.add_mutually_exclusive_group(required=True)
    for cmd in ["predict", "score", "check", "labels"]:
        opt.add_argument("--" + cmd, action="store_true")
    a = parser.parse_args()
    if a.labels:
        acquire()
        return
    if a.predict:
        predict(True)
        return
    if a.check:
        predict(False)
    report = format_report(analyze())
    if a.check:
        assert REPORT.read_text() == report
        print("match", hashfile(REPORT))
    else:
        with REPORT.open("x", encoding="utf8", newline="\n") as f:
            f.write(report)
        print("recorded", hashfile(REPORT))


if __name__ == "__main__":
    main()
