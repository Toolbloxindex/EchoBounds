"""Reduce squared residuals to contributions per coarse time interval. No measured waveform is exported."""

from pathlib import Path
import sys, json, argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "trial"))
from common import unpack
from anchored import TIME, FINE, STEP_MS, upsample, filtered


def one(cube, raw, key, methods):
    actual, valid = raw[key + "_target"], raw[key + "_valid"]
    mask = valid & (np.abs(TIME) < 16 * STEP_MS)
    y = filtered(actual, valid, 0.10)[mask]
    t = np.floor(TIME[mask] / STEP_MS + 16).astype(int).clip(0, 31)
    out = {}
    for k in methods:
        v = cube[key + "__" + k]
        p = gaussian_filter1d(upsample(v), 0.10 / FINE, mode="constant")[mask]
        a = max(0, p @ y) / max(1e-14, p @ p)
        u = (y - a * p) ** 2 / (y @ y)
        out[k] = np.bincount(t, weights=u, minlength=32)
    return out


def rebuild():
    out = {}
    for stage in ["trial", "later"]:
        d = PROJECT / "cache" / stage
        a = json.loads((PROJECT / stage / "scores.json").read_bytes())
        u = a["summary"] if stage == "trial" else a["results"]["timing"]
        for view in ["full", "apart"]:
            r = u[view]
            methods = ["timed", "blind", r["loss"]["conventional"]["best"]]
            sides = ["all"] if view == "full" else ["A", "B"]
            for name in r["events"]:

                def read(t, s):
                    b = json.loads((d / (name + "." + t + ".json")).read_bytes())
                    return unpack(
                        d / (name + "." + s + ".npz"),
                        b["predictions" if t != "outcome" else "arrays"],
                    )

                label = "forecast" if stage == "trial" else "predicted"
                forecast = read(label, label)
                raw = read("outcome", "measured" if stage == "trial" else "outcome")
                curves = [one(forecast, raw, mode, methods) for mode in sides]
                row = a["outcomes"][name]["scores"]
                bundle = out.setdefault(name, {})
                bundle[view] = {}
                for key in methods:
                    given = np.mean([row[g]["loss"][key] for g in sides])
                    arr = np.mean([r[key] for r in curves], axis=0)
                    assert np.abs(arr.sum() - given) < 1.0e-9, (name, given, arr.sum())
                    bundle[view][key] = np.round(arr, 10).tolist()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    res = rebuild()
    f = HERE / "residual.json"
    if a.record:
        assert not f.exists()
        f.write_bytes(
            (json.dumps(res, sort_keys=True, separators=(",", ":")) + "\n").encode()
        )
    assert json.loads(f.read_bytes()) == res
    print(
        len(res),
        "bursts",
        sum(len(v) for v in res.values()) * 3,
        "error profiles verified",
    )
