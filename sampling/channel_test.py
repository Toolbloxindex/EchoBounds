"""Development test of a four-band predictor against held disjoint frequencies."""

import argparse, json, hashlib
import numpy as np
from neural import HERE, R, torch
from channel import load, G
from parameters import KEYS
from intake import CACHE, read, record_path
from predict import coverage
from held import clean
from power import load_power
from anchored import read_clocks
from separation import parts, grade, metrics


def group_inputs(z, centers):
    use = coverage(z, np.sort(centers))
    obs, ph = clean(z)
    iv = np.floor((ph + 0.5) * R).astype(int).clip(0, R - 1)
    groups = np.array_split(np.flatnonzero(use), G)
    if min(map(len, groups)) < 24:
        raise ValueError("inadequate group coverage")
    x = []
    smear = []
    gaps = 0
    for group in groups:
        a = np.zeros((R, obs.shape[1]))
        np.add.at(a, iv[group], obs[group])
        count = np.bincount(iv[group], minlength=R)
        # One pseudo-observation at the band mean reduces noise at sparse phases.
        y = (
            (a + obs[group].mean(0)[None, :])
            / (count + 1)[:, None]
            * np.sqrt(len(group) / R)
        )
        x.append(y.T.ravel())
        v = np.mean(1.0 / z["f"][group] ** 3)
        smear.append(2 * z["dm"] * z["dmc"] * (400 / 16384) * v / z["step"])
        gaps += int((count == 0).sum())
    return np.stack(x), np.asarray(smear), gaps


@torch.inference_mode()
def multiband(model, z, centers):
    a, b, gaps = group_inputs(z, centers)
    x = torch.from_numpy(a[None, :]).float()
    s = torch.from_numpy(b[None, :]).float()
    blind = torch.zeros(1, dtype=torch.bool)

    def run(v, b):
        return model(v, s, b)[0].numpy().astype(float)

    raw = run(x, blind)
    forecast = dict(
        bands=raw,
        bands_blind=run(x, ~blind),
        bands_reverse=run(x.reshape(1, G, -1, R).flip(-1).reshape_as(x), blind),
    )
    return forecast, dict(missing=gaps, spread=b.tolist())


def assess(folder):
    old = json.loads((HERE / "separation.json").read_bytes())["events"]
    net = load(folder)
    rows = {}
    for k in KEYS:
        z = read(k)
        p = load_power(k)
        fpga = read_clocks(k, p)
        meta = json.loads(record_path(k).read_bytes())["metadata"]
        rows[k] = {}
        for key, (a, b) in parts(p["line"]).items():
            c, info = multiband(net, z, p["f"][a])
            got = grade(p, fpga, z, meta, b, c)
            baseline = old[k][key]
            assert got["info"] == baseline["info"]
            joint = {t: dict(**got[t], **baseline[t]) for t in ("loss", "fft")}
            rows[k][key] = dict(**joint, info=info)
            if key == "all":
                print(
                    k,
                    "correct, folded, reverse, first",
                    [
                        round(joint["loss"][m], 5)
                        for m in ["bands", "bands_blind", "bands_reverse", "timed"]
                    ],
                )
    summary = metrics(rows)
    decision = {}
    for scope in ("full", "apart"):
        means = {k: v["mean"] for k, v in summary[scope]["loss"]["values"].items()}
        fixed = [
            "classical_pair",
            "spectrum_scaled",
            "spectrum_legacy",
            "fluence_scaled",
            "fluence_legacy",
            "tail_phase",
            "tail_fold",
            "gauss_phase",
            "gauss_fold",
            "catalog",
            "positive_5",
            "positive_18",
            "positive_60",
            "positive_160",
            "gaussian",
            "smooth",
            "ridge",
        ]
        best = min(fixed, key=means.get)
        gain = 1 - means["bands"] / means["timed"]
        decision[scope] = dict(
            value=means["bands"],
            original_gain=gain,
            best_fixed=best,
            fixed_gain=1 - means["bands"] / means[best],
            passes=bool(gain >= 0.05 and means["bands"] <= means[best]),
        )
        print(scope, decision[scope])
    return dict(rows=rows, summary=summary, decision=decision)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--model", choices=["multiband", "replication"], default="multiband"
    )
    args = parser.parse_args()
    folder = HERE / args.model
    got = assess(folder)
    got["training"] = hashlib.sha256(
        (folder / "training.json").read_bytes()
    ).hexdigest()
    result = json.dumps(got, sort_keys=True, allow_nan=False, indent=2) + "\n"
    path = folder / "test.json"
    if args.check:
        assert result == path.read_text()
    else:
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(result)


if __name__ == "__main__":
    main()
