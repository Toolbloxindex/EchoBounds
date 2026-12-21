"""Clock-anchored within-band test on the eight development events.

All fitted catalog and common DM information can still depend on all channels.
Fixed high-rate grid, no fitting of time origin on the target.
"""

import argparse, json
import numpy as np
from anchored import physical_reference, read_clocks, parametric, aligned_loss, TIME
from study import upsample
from predict import coverage, estimates, collapse, STEP_MS
from intake import HERE, read, record_path, CACHE
from power import load_power
from parameters import KEYS
from pulse_grid import predict as bank_fit


def parts(line):
    a = line % 8
    return {
        "all": (a >= 0, a >= 0),
        "A": (a < 3, (a >= 4) & (a < 7)),
        "B": ((a >= 4) & (a < 7), a < 3),
    }


def blend(a, b):
    return 0.5 * a / max(np.linalg.norm(a), 1.0e-12) + 0.5 * b / max(
        np.linalg.norm(b), 1.0e-12
    )


def forecasts(z, par, centers):
    mask = coverage(z, np.sort(centers))
    row = collapse(z, mask)
    stats, c = next(estimates([row]))
    c.update(parametric(z, par, mask))
    rivals, selected = bank_fit(z, centers)
    c.update(rivals)
    c["classical_pair"] = blend(c["spectrum_scaled"], c["tail_phase"])
    c["learned_pair"] = blend(c["spectrum_scaled"], c["timed"])
    c["blind_pair"] = blend(c["spectrum_scaled"], c["blind"])
    return c, dict(
        **{
            key: stats[key]
            for key in ("n", "min_bin", "max_bin", "dm", "smear", "coarse")
        },
        bank=selected,
    )


def fft_score(y, valid, preds):
    """Fraction of reference energy recovered beyond Nyquist with a low-band scale."""
    central = abs(TIME) < 16 * STEP_MS
    live = central & valid
    if live.sum() < 0.75 * central.sum():
        raise ValueError("incomplete")
    # Interpolate gaps in a common way for the reference and for each estimate.
    # The primary waveform error still skips absent reference cells.
    x = np.arange(len(y))

    def fourier(v):
        grid = np.interp(x[central], x[live], v[live])
        return np.fft.rfft(grid - grid.mean())

    h = fourier(y)
    f = np.fft.rfftfreq(central.sum(), 1 / 32)
    low = (f > 0) & (f <= 0.5)
    high = (f > 0.5) & (f <= 2)
    bands = {"above": high, "nearby": high & (f <= 1), "far": high & (f > 1)}
    e = np.sum(abs(h[low | high]) ** 2)
    out = {}
    for name, q in preds.items():
        w = fourier(upsample(q))
        factor = max(0.0, np.vdot(w[low], h[low]).real) / max(
            1e-14, np.vdot(w[low], w[low]).real
        )
        err = abs(h - factor * w) ** 2
        diff = abs(h) ** 2 - err
        out[name] = {
            k: float(diff[band].sum() / max(1e-14, e)) for k, band in bands.items()
        }
    return out


def grade(p, frame, z, meta, target, forecast):
    y, v, d = physical_reference(p, frame, z, meta, target)
    d["coverage"] = float(v[abs(TIME) < 16 * STEP_MS].mean())
    if d["coverage"] < 0.75:
        return dict(info=d, failed="coverage")
    return dict(
        info=d, loss=aligned_loss(y, v, forecast), fft=fft_score(y, v, forecast)
    )


def playground(k):
    z = read(k)
    p = load_power(k)
    par = json.loads((CACHE / "parameters" / (k + ".json")).read_bytes())["model"]
    meta = json.loads(record_path(k).read_bytes())["metadata"]
    frame = read_clocks(k, p)
    rows = {}
    for key, (a, b) in parts(p["line"]).items():
        if key != "all":
            assert not (a & b).any()
            assert np.min(np.abs(p["f"][a, None] - p["f"][None, b])) > 0.58
        c, stats = forecasts(z, par, p["f"][a])
        r = grade(p, frame, z, meta, b, c)
        rows[key] = dict(input=stats, **r)
    return rows


def metrics(values):
    keys = list(next(iter(values.values()))["all"]["loss"])
    report = {}
    for setname, groups in [("full", ["all"]), ("apart", ["A", "B"])]:
        scores = {}
        for tag in ("loss", "above", "nearby", "far"):

            def one(r, m):
                return r["loss"][m] if tag == "loss" else r["fft"][m][tag]

            mat = []
            for event, v in values.items():
                if any("failed" in v[g] for g in groups):
                    continue
                mat.append(np.mean([[one(v[g], m) for m in keys] for g in groups], 0))
            mat = np.stack(mat)
            sign = 1 if tag == "loss" else -1
            q = mat[:, keys.index("timed")]
            row = {
                m: dict(
                    mean=float(a.mean()),
                    wins_against_timed=int(np.sum(sign * (a - q) < 0)),
                    median_delta=float(np.median(a - q)),
                )
                for m, a in zip(keys, mat.T)
            }
            order = sorted(row, key=lambda m: sign * row[m]["mean"])
            if tag in ("loss", "above"):
                print(
                    setname,
                    tag,
                    len(mat),
                    [
                        (m, round(row[m]["mean"], 5), row[m]["wins_against_timed"])
                        for m in order[:10]
                    ],
                    flush=True,
                )
            scores[tag] = dict(n=len(mat), values=row)
        report[setname] = scores
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    values = {}
    for k in KEYS:
        values[k] = playground(k)
        print(
            k,
            [
                (i, round(x["info"]["coverage"], 3), round(x["info"]["snr"], 1))
                for i, x in values[k].items()
            ],
            flush=True,
        )
    stats = metrics(values)
    file = HERE / "separation.json"
    data = (
        json.dumps(
            dict(events=values, stats=stats), sort_keys=True, allow_nan=False, indent=2
        )
        + "\n"
    )
    if a.check:
        assert data == file.read_text()
    else:
        with file.open("x", encoding="utf8", newline="\n") as f:
            f.write(data)


if __name__ == "__main__":
    main()
