"""An intensity-only priority score. Does not read beam data or assessment files."""

from pathlib import Path
import numpy as np
from neural import torch, load_net, prepare
from held import clean
from predict import collapse
from sideband import regress
from anchored import parametric


def high_fraction(x):
    v = np.abs(np.fft.rfft(x)) ** 2
    return float(v[25:44].sum() / max(1e-12, v[1:44].sum()))


def score(v):
    return float(np.vdot(v, v).real)


def network():
    prepare()
    return load_net(Path(__file__).resolve().parents[1] / "sampling/primary")


@torch.inference_mode()
def rank(z, par, model):
    obs, phase = clean(z)
    use = np.ones(len(obs), bool)
    f = z["f"]
    spread = (
        2
        * float(z["dmc"])
        * float(z["dm"])
        * (400.0 / 16384)
        / (f**3 * float(z["step"]))
    )
    d, _ = regress(obs, phase, f, z["row"], spread, 12530)
    strength = np.maximum(z["fit"], 0).sum(axis=1) / z["noise"][1]
    strength /= max(np.sqrt(np.mean(strength**2)), 1e-10)
    wt, _ = regress(obs * strength[:, None], phase, f, z["row"], spread, 12530)
    coarse = obs.sum(axis=0) / np.sqrt(len(obs))
    snr = float(
        max(
            np.convolve(coarse, np.ones(r) / np.sqrt(r), "valid").max()
            for r in [1, 2, 4, 8, 16]
        )
    )
    p = parametric(z, par, use)["spectrum_scaled"]
    q = high_fraction(p)
    y, _, stats = collapse(z, use)
    pred = model(
        torch.tensor(y[None], dtype=torch.float32),
        torch.tensor([stats["smear"]], dtype=torch.float32),
        torch.tensor([False]),
    )[0].numpy()
    return dict(
        energy=score(d["first"]),
        shuffled=score(d["random"]),
        reversed=score(d["reversed"]),
        weighted=score(wt["first"]),
        snr=snr,
        catalog=q,
        network=high_fraction(pred),
        product=q * snr**2,
    )
