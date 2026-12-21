"""Cross-channel squared-error test for measured fractional arrival times."""

import numpy as np
import argparse, json
from intake import HERE, NAMES, FIRST, read, check


def clean(z):
    mean, std = z["noise"]
    obs = (z["y"] - mean[:, None]) / std[:, None]
    phase = z["delay"] / z["step"]
    # The origin only translates the final reconstruction. Across this band
    # each integer-aligned frequency has a known residual inside one sample.
    frac = phase - (phase.max() + phase.min()) / 2
    assert np.isfinite(obs).all() and np.ptp(frac) < 1.02
    return obs, frac


def pair(obs, frac, row, train, seed):
    """For each 25 MHz stripe fit a trace and its derivative on design data only."""
    rng = np.random.default_rng(seed)
    sums = {k: np.zeros(4) for k in ("timed", "random", "reverse", "offset")}
    n = 0
    for b in range(16):
        design = (row // 1024 == b) & train
        test = (row // 1024 == b) & ~train
        if test.sum() < 16 or design.sum() < 16:
            continue
        ref = obs[design].mean(0)
        s2 = ref * ref * int(design.sum())
        smooth = ref * s2 / (s2 + 9.0)
        v = (smooth[2:] - smooth[:-2]) * 0.5
        a = (smooth[2:] + smooth[:-2] - 2 * smooth[1:-1]) * 0.5
        center = frac[design].mean()
        variance = frac[design].var()
        actual = frac[test] - center
        error = obs[test, 1:-1] - ref[None, 1:-1]
        n += int(test.sum())
        # Correct and negative controls have identical numbers of coefficients.
        for mode, u in (
            ("timed", actual),
            ("random", rng.permutation(actual)),
            ("reverse", -actual),
            ("offset", actual),
        ):
            shift = u[:, None] * v[None, :] + (u[:, None] ** 2 - variance) * a[None, :]
            if mode == "offset":
                shift = np.roll(shift, 15, axis=1)
            diff = 2 * error * shift - shift**2
            sums[mode] += np.array(
                [diff.sum(), (shift**2).sum(), (error**2).sum(), diff[:, 16:30].sum()]
            )
    if n < 128:
        raise ValueError("insufficient test data")
    return n, sums


def study(k, tile=32):
    z = read(k)
    x, phi = clean(z)
    row = z["row"]
    mask = (row // tile) % 2 == 0
    # Primary split is even to odd. Reversal is a related sensitivity test.
    raw = {}
    for role, design in (("forward", mask), ("reverse", ~mask)):
        n, sums = pair(x, phi, row, design, 199381 + NAMES.index(k))
        raw[role] = {
            "n": n,
            "results": {
                m: {
                    "decrease": float(v[0]),
                    "cost": float(v[1]),
                    "pooled": float(v[2]),
                    "center": float(v[3]),
                    "unit_noise": float(v[0] / (2 * np.sqrt(max(1.0e-9, v[1])))),
                }
                for m, v in sums.items()
            },
        }
    return raw


def summary(rows):
    for role in ("forward", "reverse"):
        for name in ("timed", "random", "reverse", "offset"):
            xs = [r[role]["results"][name] for r in rows.values()]
            d = np.array([v["decrease"] for v in xs])
            print(
                role,
                name,
                "positive",
                int((d > 0).sum()),
                "/",
                len(xs),
                "sum",
                round(d.sum(), 2),
                "median",
                round(np.median(d), 3),
                "standardized median",
                round(np.median([v["unit_noise"] for v in xs]), 3),
            )


def main():
    if not __debug__:
        raise SystemExit("use assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--check", action="store_true")
    arg = cli.parse_args()
    names = FIRST if arg.preview else NAMES
    valid = [k for k in names if check(k) == "OK"]
    rows = {k: study(k) for k in valid}
    for k, r in rows.items():
        print(k, end=" ")
        print(
            [
                (round(v["decrease"], 2), round(v["unit_noise"], 2))
                for v in r["forward"]["results"].values()
            ]
        )
    summary(rows)
    if arg.preview:
        return
    control = {k: study(k, 128) for k in valid}
    print("Larger stripes")
    summary(control)
    meta = dict(
        primary="32 consecutive channel blocks. Even blocks predict odd. Lower SSE counts as a win.",
        names=list(names),
        counts=len(valid),
        standard=rows,
        large=control,
        omitted=[k for k in names if k not in valid],
    )
    serial = (
        json.dumps(meta, sort_keys=True, allow_nan=False, indent=2, default=float)
        + "\n"
    ).encode()
    file = HERE / "cross.json"
    if arg.record:
        with file.open("xb") as f:
            f.write(serial)
    else:
        stored = json.loads(file.read_bytes())

        def check_values(a, b):
            if type(b) is float:
                assert np.isclose(a, b, rtol=1e-8, atol=1e-7)
            elif type(b) is dict:
                assert a.keys() == b.keys()
                for key in b:
                    check_values(a[key], b[key])
            else:
                assert a == b

        check_values(json.loads(serial), stored)
        print("PASS cross-prediction replay")


if __name__ == "__main__":
    main()
