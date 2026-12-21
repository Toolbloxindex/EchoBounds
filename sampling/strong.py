"""Stress test on the eight development events. Directly evaluate the coarse fitted model."""

import json, argparse
import numpy as np
from scipy.special import erfcx, erfc
from intake import HERE, CACHE, read
from predict import (
    coverage,
    fine_frequencies,
    DIRECT,
    FORECAST,
    open_prediction,
    STEP_MS,
    R,
)
from power import load_power
from study import stack, evaluate, quant


def pdf(t, mu, sigma, tau):
    """Gaussian of integral 1, convolved with a causal exponential of integral 1."""
    z = (t - mu) / sigma
    if np.max(tau) <= 0:
        return np.exp(-0.5 * z * z) / (np.sqrt(2 * np.pi) * sigma)
    if np.any(tau <= 0):
        raise ValueError("mixed active and inactive scales")
    r = sigma / tau
    u = (r - z) / np.sqrt(2.0)
    a = np.exp(-0.5 * z * z) * erfcx(np.maximum(0.0, u))
    b = np.exp(np.minimum(0.0, r * (0.5 * r - z))) * erfc(u)
    return np.where(u >= 0, a, b) / (2 * tau)


def component(par, key, j):
    a = par[key]
    return a[j] if len(a) > 1 else a[0]


def native(z, par, mask, ngroup=96, over=4):
    """Use only the intensity file, its fit parameters and the matched band.

    Minimize dependence on a particular version of the spectrum normalization
    by integrating each channel's already fitted profile as well. Split energy
    between components using both PBF conventions. They agree for a single pulse.
    """
    t = ((np.arange(48 * R * over) + 0.5) / (R * over) - 24.5) * STEP_MS
    f = z["f"][mask]
    std = z["noise"][1, mask]
    fluence = np.maximum(0.0, z["fit"][mask]).sum(1) / std
    data = {}
    for norm in (True, False):

        def field(j, key):
            return component(par, key, j)

        def spec(j):
            u = np.log(f / field(j, "ref_freq"))
            a = field(j, "amplitude") * np.log(10.0)
            logy = a + u * (
                field(j, "spectral_index") + u * field(j, "spectral_running")
            )
            width = field(j, "burst_width")
            tau = field(j, "scattering_timescale")
            return logy + np.log(
                np.sqrt(2 * np.pi) * width if norm or tau == 0 else 2 * tau
            )

        components = len(z["peak"])
        assert components == len(par["burst_width"])
        h = np.stack([spec(j) for j in range(components)])
        h = np.exp(h - h.max())
        assert np.isfinite(h).all()
        w = h / np.maximum(h.sum(0), 1e-50) * fluence[None, :]
        d = h / std
        signal = np.zeros((2, len(t)))
        cuts = np.linspace(0, len(f), min(len(f), ngroup) + 1, dtype=int)[:-1]
        for j in range(components):
            ref = field(j, "ref_freq")
            tau0 = 1000 * field(j, "scattering_timescale")
            if tau0 <= 0:
                u = pdf(t, z["peak"][j], 1000 * field(j, "burst_width"), 0.0)
                signal += np.array([w[j].sum(), d[j].sum()])[:, None] * u
                continue
            # At the coarse DM there is no dispersion between frequency centers.
            # Intrachannel dispersive blurring is removed from this comparator.
            wt = np.stack([np.add.reduceat(x[j], cuts) for x in (w, d)])
            fm = np.add.reduceat(f, cuts) / np.diff(np.r_[cuts, len(f)])
            tau = tau0 * (fm / ref) ** field(j, "scattering_index")
            p = pdf(
                t[None, :], z["peak"][j], 1000 * field(j, "burst_width"), tau[:, None]
            )
            signal += wt @ p
        for tag, u in zip(("fluence", "spectrum"), signal):
            s = u.reshape(-1, over).mean(1)
            data[tag + ("_scaled" if norm else "_legacy")] = s / max(1e-12, s.max())
        if components == 1:
            break
    for m in ["fluence", "spectrum"]:
        data.setdefault(m + "_legacy", data[m + "_scaled"])
    return data


def shape(global_ref):
    data = {}
    for name in DIRECT:
        z = read(name)
        par = json.loads((CACHE / "parameters" / (name + ".json")).read_bytes())[
            "model"
        ]
        mask = coverage(z, fine_frequencies(name))
        c = native(z, par, mask)
        q = native(z, par, mask, 192, 8)
        quadrature = max(
            float(np.linalg.norm(q[m] - c[m]) / np.linalg.norm(q[m])) for m in q
        )
        curves = open_prediction(name + "_matched", global_ref)
        c.update(
            {k: curves[k] for k in ("timed", "catalog", "blind", "reverse", "scramble")}
        )
        source = load_power(name)
        print(name, "fine-grid change", round(quadrature, 7))
        for tag, dm in [("coherent", source["dm"]), ("coarse", z["dm"])]:
            y, ok, stats = stack(source, dm)
            for s in [0.10, 0.05, 0.20]:
                k = f"{tag}_{s:.2f}"
                score = evaluate(y, ok, c, s)
                data.setdefault(k, {})[name] = {
                    "n": len(z["peak"]),
                    "quadrature": quadrature,
                    "loss": {m: p["loss"] for m, p in score["results"].items()},
                }
    return data


def summarize(ds):
    met = list(next(iter(ds.values()))["loss"])
    mat = np.array([[r["loss"][m] for m in met] for r in ds.values()])
    avg = dict(zip(met, mat.mean(0).tolist()))
    controls = [m for m in met if m.startswith(("fluence", "spectrum", "catalog"))]
    best = min(controls, key=avg.get)
    c = mat[:, [met.index(m) for m in controls]]
    target = mat[:, met.index("timed")]
    rng = np.random.default_rng(10838)
    ix = rng.integers(len(mat), size=(10000, len(mat)))
    gain = 1 - target[ix].mean(1) / c[ix].mean(1).min(1)
    return dict(
        mean=avg,
        best=best,
        relative=1 - avg["timed"] / avg[best],
        bootstrap=quant(gain),
        wins=int((target < mat[:, met.index(best)]).sum()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    res = shape(json.loads(FORECAST.read_bytes()))
    summary = {k: summarize(v) for k, v in res.items()}
    for k, v in summary.items():
        print(
            k,
            v["best"],
            round(v["relative"], 5),
            v["wins"],
            [round(x, 3) for x in v["bootstrap"]],
        )
    print("primary", summary["coherent_0.10"]["mean"])
    payload = (
        json.dumps(
            dict(events=res, summary=summary), sort_keys=True, allow_nan=False, indent=2
        )
        + "\n"
    )
    path = HERE / "strong.json"
    if a.check:
        assert payload == path.read_text()
    else:
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(payload)


if __name__ == "__main__":
    main()
