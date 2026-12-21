"""Freeze estimates before consuming any fine power profiles or morphology labels."""

import json
from hashlib import sha256
from datetime import datetime, timezone

from neural import np, torch, prepare, load_net, weights, blur, pool, classical, R, HERE
from intake import CACHE, NAMES, check, read
from held import clean
from power import STORE, REC

from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

DIRECT = (
    "FRB20181231C",
    "FRB20190102A",
    "FRB20190106B",
    "FRB20181221A",
    "FRB20190110A",
    "FRB20181221B",
    "FRB20181220A",
    "FRB20181209A",
)
WEIGHTS = "58eda5e071e4531840a3957f7f1ab1f461e3da88dfb37832bc725eb27ba96741"
BLIND = ("pool", "smooth_pool", "inverse_pool", "blind")
AWARE = (
    "staggered",
    "smooth",
    "ridge",
    "positive_5",
    "positive_18",
    "positive_60",
    "positive_160",
    "gaussian",
    "catalog",
)
CONTROLS = ("reverse", "scramble", "noise", "empty")
KEYS = ("timed",) + BLIND + AWARE + CONTROLS
FORECAST = HERE / "forecasts.json"
LOCAL = CACHE / "predictions"
STEP_MS = 0.98304
DT = STEP_MS / R


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


def proof():
    return {
        f: hashfile(HERE / f)
        for f in (
            "SCORES.md",
            "POWER.md",
            "intake.py",
            "held.py",
            "neural.py",
            "predict.py",
            "primary/weights.npz",
        )
    }


def fine_frequencies(k):
    # Access only the frequency metadata of stations retained in power.py.
    with np.load(STORE / (k + ".npz"), allow_pickle=False) as fp:
        f = fp["f"]
    rec = json.loads((REC / (k + ".json")).read_bytes())
    assert sha256(f.tobytes()).hexdigest() == rec["arrays"]["f"]
    return np.sort(f)


def coverage(z, f):
    ii = np.searchsorted(f, z["f"])
    dist = np.minimum(
        abs(z["f"] - f[np.maximum(ii - 1, 0)]),
        abs(z["f"] - f[np.minimum(ii, len(f) - 1)]),
    )
    return dist <= 400 / 2048 + 1e-10


def collapse(z, mask):
    obs, phase = clean(z)
    n = int(mask.sum())
    iv = np.floor((phase[mask] + 0.5) * R).astype(int).clip(0, R - 1)
    count = np.bincount(iv, minlength=R)
    if n < 128 or count.min() < 2:
        raise ValueError("inadequate sampling")

    def form(y):
        return np.stack([y[iv == i].mean(0) for i in range(R)], 1).ravel() * np.sqrt(
            n / R
        )

    y = form(obs[mask])
    model = np.maximum(z["fit"][mask], 0) / z["noise"][1, mask, None]
    energy = model.sum(1)
    center = (
        np.average(z["f"][mask], weights=energy)
        if energy.sum() > 0
        else z["f"][mask].mean()
    )
    smear = 2 * z["dm"] * z["dmc"] * (400 / 16384) / center**3 / z["step"]
    return (
        y,
        form(model),
        dict(
            n=n,
            min_bin=int(count.min()),
            max_bin=int(count.max()),
            center=float(center),
            smear=float(smear),
            coarse=len(z["peak"]),
            dm=float(z["dm"]),
        ),
    )


def prominence(x):
    v = gaussian_filter1d(x, 0.10 / DT, mode="constant")
    _, p = find_peaks(v, distance=int(np.ceil(0.2 / DT)), prominence=0)
    ps = np.sort(p["prominences"])
    return float(ps[-2] / ps[-1]) if len(ps) > 1 and ps[-1] > 0 else 0.0


def gaussian(y, h):
    """Single positive Gaussian with amplitude profiled out after integration."""
    t = (np.arange(len(y)) + 0.5) / R

    def function(par, project=False):
        a, b = par
        p = np.exp(-0.5 * ((t - a) / np.exp(b)) ** 2)
        q = np.fft.irfft(h * np.fft.rfft(p))
        mult = max(0.0, q @ y / max(1e-12, q @ q))
        if project:
            return mult * p
        return mult * q - y

    sm = gaussian_filter1d(y, R * 0.4)
    center = t[sm.argmax()]
    best = min(
        (
            least_squares(
                function,
                [center, np.log(scale)],
                bounds=([-1, np.log(0.04)], [len(y) / R + 1, np.log(12.0)]),
                max_nfev=100,
            )
            for scale in (0.15, 0.9, 3.0)
        ),
        key=lambda a: a.cost,
    )
    return function(best.x, True)


@torch.inference_mode()
def estimates(rows):
    prepare()
    folder = HERE / "primary"
    assert hashfile(folder / "weights.npz") == WEIGHTS
    model = load_net(folder)
    y = torch.from_numpy(np.stack([v[0] for v in rows])).float()
    f = torch.from_numpy(np.stack([v[1] for v in rows])).float()
    s = torch.tensor([v[2]["smear"] for v in rows], dtype=torch.float32)
    blind = torch.zeros(len(y), dtype=torch.bool)
    h = weights(s, y.shape[-1])
    rng = np.random.default_rng(7441)
    scramble = torch.stack(
        [r.reshape(-1, R)[:, rng.permutation(R)].reshape(-1) for r in y]
    )
    rev = y.reshape(len(y), -1, R).flip(-1).reshape_as(y)
    p = pool(y)
    preds = dict(
        timed=model(y, s, blind),
        blind=model(y, s, ~blind),
        reverse=model(rev, s, blind),
        scramble=model(scramble, s, blind),
        noise=model(torch.randn_like(y), s, blind),
        empty=model(torch.zeros_like(y), s, blind),
        pool=p.clamp_min(0),
        smooth_pool=torch.tensor(
            gaussian_filter1d(p.numpy(), 0.35 * R, axis=1)
        ).clamp_min(0),
        inverse_pool=classical(p, s, 0.060, 48),
        staggered=y.clamp_min(0),
        smooth=torch.tensor(gaussian_filter1d(y.numpy(), 0.2 * R, axis=1)).clamp_min(0),
        ridge=classical(y, s, 0.060),
        catalog=classical(f, s, 0.0002, 128),
        gaussian=torch.tensor(
            np.stack(
                [gaussian(u.numpy().astype(float), v.numpy()) for u, v in zip(y, h)]
            )
        ),
    )
    for lam in (5, 18, 60, 160):
        preds["positive_" + str(lam)] = classical(y, s, lam * 0.001, 48)
    assert set(preds) == set(KEYS)
    out = {m: preds[m].numpy().astype(np.float64) for m in KEYS}
    sec = {m: np.array([prominence(p) for p in v]) for m, v in out.items()}
    for j, key in enumerate(rows):
        forecast = {m: v[j] for m, v in out.items()}
        assert all(np.isfinite(v).all() and (v >= 0).all() for v in forecast.values())
        forward = blur(preds["timed"], h)[j]
        err = float(torch.mean((y[j] - forward).square()))
        yield (
            dict(
                **key[2],
                prominence={m: float(v[j]) for m, v in sec.items()},
                forward_mse=err,
            ),
            forecast,
        )


def gather():
    for k in NAMES:
        if check(k) != "OK":
            continue
        z = read(k)
        yield k, collapse(z, np.ones_like(z["f"], dtype=bool))
        if k in DIRECT:
            yield k + "_matched", collapse(z, coverage(z, fine_frequencies(k)))


def predict(write=False):
    if write and FORECAST.exists():
        raise FileExistsError("already frozen")
    rows = dict(gather())
    assert len(rows) == 34 + len(DIRECT)
    LOCAL.mkdir(exist_ok=True)
    records = {}
    pending = {}
    for name, (stats, curves) in zip(rows, estimates(list(rows.values())), strict=True):
        hashes = {m: sha256(y.tobytes()).hexdigest() for m, y in curves.items()}
        records[name] = dict(**stats, hashes=hashes)
        pending[name] = curves
        if write:
            np.savez(LOCAL / (name + ".npz"), **curves)
    if write:
        data = dict(
            utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            files=proof(),
            predictions=records,
        )
        with FORECAST.open("x", encoding="utf8", newline="\n") as f:
            json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
        print("forecast archive", hashfile(FORECAST), data["utc"], len(records))
    else:
        saved = json.loads(FORECAST.read_bytes())
        assert saved["files"] == proof()
        for k, r in records.items():
            assert saved["predictions"][k] == r, k
        assert set(records) == set(saved["predictions"])
        for name, curves in pending.items():
            path = LOCAL / (name + ".npz")
            if not path.exists():
                np.savez(path, **curves)
            open_prediction(name, saved)
        print("checked locked predictions", len(records))
    return records


def open_prediction(k, doc):
    if k not in doc["predictions"]:
        raise KeyError(k)
    with np.load(LOCAL / (k + ".npz"), allow_pickle=False) as f:
        out = {m: f[m] for m in KEYS}
    assert doc["predictions"][k]["hashes"] == {
        m: sha256(y.tobytes()).hexdigest() for m, y in out.items()
    }
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--predict", action="store_true")
    a = parser.parse_args()
    predict(a.predict)
