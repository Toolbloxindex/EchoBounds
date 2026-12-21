"""An independent observer-frame point-lens exposure integral.

Keep the reference counting rule, the instrumental phase condition and the
extra pulse-shape assumption as separate outputs.
"""

from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import roots_legendre
from acquire import CACHE, load, verify, REV
import json, hashlib, argparse

ROOT = Path(__file__).resolve().parent
RECEIPT = ROOT / "rates.json"
MASSES = (30, 100, 300, 1000, 10000)
OMEGA_M = 0.3111
OMEGA_DM = 0.2621
OMEGA_RAD = 2.4728e-5 * (1 + 0.22710731766 * 3.046) / 0.6766**2
TICK = 0.98304
TAU_SOLAR_MS = 4 * 6.67e-11 * 1.9891e30 * 1e3 / 299792458**3


def read_catalog():
    repeat = load("first_repeaters")
    others = load("non_repeater")
    combined = np.concatenate([repeat, others])
    assert len(set(combined["tns_name"])) == len(combined)
    assert np.all(combined["sub_num"] == 0)
    good = (combined["snr_fitb"] > 0) & np.isfinite(combined["snr_fitb"])
    tab = combined[good]
    rep = (np.arange(len(combined)) < len(repeat))[good]
    dm = tab["dm_exc_ymw16"]
    sn = tab["snr_fitb"]
    w = 1000 * tab["width_fitb"]
    assert np.all(np.isfinite(dm)) and np.all(w > 0) and np.all(np.isfinite(w))
    # Match the inversion of DM = 855*z + 200/(1+z) in the reference implementation.
    x = dm - 855
    z = (x + np.sqrt(x * x + 3420 * (dm - 200))) / 1710
    z = np.where(z > 0, z, 1e-3)
    assert np.all((z > 0) & (z < 10))
    return dict(
        n0=len(combined),
        z=z,
        w=w,
        sn=sn,
        rep=rep,
        dm=dm,
        bc=1000 * tab["bc_width"],
        event=tab["event_id"],
        scatter=1000 * tab["scat_time"],
    )


def E(z):
    x = 1 + z
    return np.sqrt(1 + OMEGA_M * (x**3 - 1) + OMEGA_RAD * (x**4 - 1))


@lru_cache(maxsize=12)
def points(n):
    x, w = roots_legendre(n)
    return (x + 1) * 0.5, w * 0.5


def chi(z, n=16):
    x, w = points(n)
    out = np.zeros_like(z)
    for t, b in zip(x, w, strict=True):
        out += b / E(z * t)
    return z * out


def path(zs, n):
    t, w = points(n)
    z = zs[:, None] * t
    r = chi(z)
    s = chi(zs)[:, None]
    kernel = 1.5 * OMEGA_DM * (1 + z) * r * (1 - r / s) / E(z) * zs[:, None] * w
    assert np.all(kernel >= 0)
    return kernel, (1 + z) * TAU_SOLAR_MS


def B(u):
    return u + np.sinh(u)


def area(u):
    return 4 * np.sinh(0.5 * u) ** 2


def invert(t):
    # Solve u+sinh u = t. The positive initial value is a one-sided upper bound.
    u = np.arcsinh(t)
    for _ in range(6):
        u = u - (B(u) - t) / (1 + np.cosh(u))
    return u


def primitive(u):
    return 0.5 * np.sinh(2 * u) - u + 2 * u * np.cosh(u) - 2 * np.sinh(u)


def weighted(u0, top, g1, g2, b):
    # Integrate max(0,min(1,b*B(u)-1)) d y^2, already cut at the burst width.
    a = np.minimum(top, np.maximum(g1, u0))
    c = np.minimum(top, np.maximum(g2, u0))
    delta = b * (primitive(c) - primitive(a)) - (area(c) - area(a))
    return np.maximum(0, area(top) - area(c) + np.maximum(delta, 0))


@lru_cache(maxsize=1)
def shape_inverse():
    # log R = 2*u = sinh(2*t)-2*t. The critical separation in sigma is 2*cosh(t).
    t = np.linspace(0, 1.56, 50001)
    u = 0.5 * np.sinh(2 * t) - t
    x = B(u) / (2 * np.cosh(t))
    assert np.all(np.diff(x) > 0)
    return PchipInterpolator(x, u, extrapolate=False), float(x[-1]), float(u[-1])


def by_source(catalog, paths, mass, tick=TICK, all_gates=True):
    k, scale = paths
    b = scale * mass
    u0 = invert(catalog["w"][:, None] / b)
    top = 0.5 * np.maximum(0, np.log(catalog["sn"][:, None] / 10))

    def after(u):
        return np.maximum(0, area(top) - area(u))

    def reduce(x):
        return np.sum(k * x, axis=1)

    window = after(u0)
    out = {"nominal": reduce(window)}
    if not all_gates:
        return out
    g1 = invert(tick / b)
    g2 = invert(2 * tick / b)
    one = after(np.maximum(u0, g1))
    two = after(np.maximum(u0, g2))
    phase = weighted(u0, top, g1, g2, b / tick)
    # This additional gate is conditional on treating the intrinsic width as a Gaussian sigma.
    interp, maxw, maxu = shape_inverse()
    assert top.max() < maxu
    g = interp(np.minimum(catalog["w"][:, None] / b, maxw))
    shaped = weighted(np.maximum(g, u0), top, g1, g2, b / tick)
    assert np.max(phase - one) < 1e-9 and np.min(phase - two) > -1e-9
    assert np.max(shaped - phase) < 1e-9 and np.min(one) >= 0
    out.update(
        one=reduce(one),
        two=reduce(two),
        phase=reduce(phase),
        shape=reduce(shaped),
        gaussian=reduce(after(np.maximum(g, u0))),
    )
    return out


def describe(sums):
    return {key: float(x.sum()) for key, x in sums.items()}


def load_reference():
    name = "fpbh_bound/FRB_fpbh_vs_ML.txt"
    path = CACHE / Path(name).name
    verify(name, path.read_bytes())
    nums = np.loadtxt(path)
    assert nums.shape == (50, 2)
    return nums


def compare_table(catalog, path48):
    ref = load_reference()
    n = len(catalog["z"])
    limits = {"one": 1.0, "three": 3.0, "poisson": float(-np.log(0.05))}
    limits["repository_95"] = float(np.log1p(-limits["poisson"] / n) / np.log1p(-1 / n))
    obs = []
    for mass, f in ref:
        tau = float(by_source(catalog, path48, mass, all_gates=False)["nominal"].sum())
        obs.append(
            dict(mass=float(mass), reported=float(f), optical=tau, count=float(tau * f))
        )
    err = {}
    for name, q in limits.items():
        err[name] = {
            "all_max": max(abs(q / item["count"] - 1) for item in obs),
            "high_max": max(
                abs(q / item["count"] - 1) for item in obs if item["mass"] >= 300
            ),
        }
    return dict(rows=obs, limits=limits, relative_error=err)


def report():
    c = read_catalog()
    info = dict(
        retained=len(c["z"]),
        removed=int(c["n0"] - len(c["z"])),
        first_repeaters=int(c["rep"].sum()),
        below_snr=int((c["sn"] < 10).sum()),
        shorter_than_tick=int((c["w"] < TICK).sum()),
        nonzero_scatter=int((c["scatter"] > 0).sum()),
        n_floored=int((c["dm"] <= 200).sum()),
        sigma_percentile_ms=np.percentile(c["w"], [10, 50, 90]).tolist(),
    )
    out = dict(
        assumption="Unimodal, positive copies. Shapes and phase give upper bounds on resolvable exposure, not rates of discovery.",
        revision=REV,
        sample=info,
        convergence={},
        mass={},
        group={},
        origins={},
    )
    for n in (16, 48, 96):
        pt = path(c["z"], n)
        if n == 96:
            out["reference"] = compare_table(c, pt)
        for mass in MASSES:
            raw = by_source(c, pt, mass)
            sums = describe(raw)
            out["convergence"].setdefault(str(mass), {})[str(n)] = sums
            if n == 96:
                out["mass"][str(mass)] = sums
                if mass == 100:
                    tiny = by_source(c, pt, mass, tick=TICK * 1e-6)
                    assert np.max(np.abs(tiny["phase"] - raw["nominal"])) < 1e-10
                    out["tiny_step_error"] = float(
                        abs(tiny["phase"].sum() - raw["nominal"].sum())
                    )
                families = {
                    "nonrepeaters": ~c["rep"],
                    "first_repeaters": c["rep"],
                    "no_scatter": c["scatter"] == 0,
                    "reported_scatter": c["scatter"] > 0,
                    "sigma_below_tick": c["w"] < TICK,
                    "sigma_above_or_equal": c["w"] >= TICK,
                }
                by = {
                    key: dict(
                        n=int(ok.sum()), **describe({m: v[ok] for m, v in raw.items()})
                    )
                    for key, ok in families.items()
                }
                out["group"][str(mass)] = by
                out["origins"][str(mass)] = int((raw["nominal"] > 0).sum())
    for mass, d in out["mass"].items():
        phi = d["phase"] / d["nominal"]
        print(
            mass,
            round(d["nominal"], 6),
            round(phi, 6),
            round(d["shape"] / d["nominal"], 6),
            "nonrepeater",
            round(
                out["group"][mass]["nonrepeaters"]["phase"]
                / out["group"][mass]["nonrepeaters"]["nominal"],
                6,
            ),
            flush=True,
        )
    mid = out["mass"]["100"]
    control = out["mass"]["10000"]
    hi = out["reference"]["relative_error"]["repository_95"]["high_max"]
    out["test"] = {
        "primary_loss": 1 - mid["phase"] / mid["nominal"],
        "control_loss": 1 - control["phase"] / control["nominal"],
        "high_mass_error": hi,
    }
    out["test"]["primary_pass"] = out["test"]["primary_loss"] >= 0.25 and hi <= 0.02
    out["test"]["normalized_discrepancy"] = hi >= 0.1
    print(info, out["test"])
    print(out["reference"]["relative_error"])
    return out


def stable(x):
    if isinstance(x, float):
        if not np.isfinite(x):
            raise ArithmeticError("nonfinite")
        return float(f"{x:.10g}")
    if isinstance(x, dict):
        return {k: stable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [stable(v) for v in x]
    return x


def close(x, y):
    if type(x) != type(y):
        return False
    if isinstance(x, float):
        return abs(x - y) <= 1e-9 * max(1.0, abs(y))
    if isinstance(x, list):
        return len(x) == len(y) and all(close(a, b) for a, b in zip(x, y))
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(close(x[k], y[k]) for k in x)
    return x == y


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--record", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise SystemExit("use assertions")
    record = stable(report())
    record["digests"] = {
        n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest()
        for n in ("acquire.py", "inputs.json", "exposure.py")
    }
    if args.record:
        with RECEIPT.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(record, f, sort_keys=True, allow_nan=False, indent=2)
            f.write("\n")
    else:
        if not close(record, json.loads(RECEIPT.read_bytes())):
            raise ValueError("changed reference")
        print(
            "PASS 50 tabulation points, three orders of quadrature, five registered masses, six subgroups and short-cadence limit"
        )


if __name__ == "__main__":
    main()
