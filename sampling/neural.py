"""Recover a nonnegative pulse profile from offset, averaged intensity samples.

Training uses simulated profiles only. The operator integrates one receiver
frame and a uniform dispersion interval, with the latter varying by pulse.
"""

from pathlib import Path
import os, sys, time, json

for k in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
os.environ["CUDA_CACHE_DISABLE"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["CUDA_MODULE_LOADING"] = "LAZY"
HERE = Path(__file__).resolve().parent
if (HERE.parents[1] / "Control/gpu/torch").is_dir():
    sys.path[:0] = [
        str(HERE.parents[1] / "Control/gpu"),
        str(HERE.parents[1] / "ColabScout/vendor/optical"),
    ]
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from torch import nn
from torch.nn import functional as F

import subprocess


def prepare(seed=624713):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def health():
    args = [
        "nvidia-smi",
        "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.free",
        "--format=csv,noheader,nounits",
    ]
    row = subprocess.check_output(args, text=True, timeout=10).splitlines()[0]
    t, p, u, m = map(float, row.split(","))
    return dict(temperature=t, watts=p, busy=u, free_mib=m)


class Meter:
    def __init__(self, deadline=480, device="cuda"):
        import psutil

        self.proc = psutil.Process()
        self.device = device
        self.start = time.monotonic()
        self.deadline = deadline
        self.points = []
        if os.name == "nt":
            self.proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        if self.device == "cuda":
            assert torch.cuda.is_available()
            torch.cuda.set_per_process_memory_fraction(0.46)
        self.step("start")

    def step(self, tag):
        if self.device == "cuda":
            torch.cuda.synchronize()
            s = health()
            s.update(
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
            )
        else:
            s = dict(allocated=0, reserved=0, temperature=0)
        s.update(wall=time.monotonic() - self.start, cpu=time.process_time(), tag=tag)
        rss = self.proc.memory_info()
        s["rss"] = max(rss.rss, getattr(rss, "peak_wset", 0))
        self.points.append(s)
        if (
            s["temperature"] >= 74
            or s["reserved"] >= 4 * 2**30
            or s["wall"] > self.deadline - 6
            or (HERE / "PAUSE").exists()
        ):
            raise RuntimeError("resource stop")
        return s


from datetime import datetime, timezone
import hashlib, argparse

R = 16
SPAN = 16
WIDTH = R * SPAN
TAG = "stagger-01"


def weights(s, n):
    """Fourier response of a rectangular bin with intra-channel smearing."""
    t = torch.arange(n, device=s.device, dtype=s.dtype)
    t = torch.minimum(t, n - t)[None, :] / R
    g = s.reshape(-1, 1).clamp_min(0.001)
    # overlap of two intervals of lengths 1 and g, divided by g
    x = torch.minimum((0.5 + 0.5 * g - t).clamp_min(0.0), g.clamp_max(1.0)) / g
    return torch.fft.rfft(x / x.sum(-1, keepdim=True))


def blur(x, w):
    return torch.fft.irfft(torch.fft.rfft(x) * w, n=x.shape[-1])


def unit(x):
    return x / (x.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-6))


def pool(y):
    return (
        y.reshape(len(y), -1, R).mean(2, keepdim=True).expand(-1, -1, R).reshape_as(y)
    )


def draw(n, device, difficulty="mixed"):
    """Generate a pulse before temporal averaging, then noisy integrals."""

    def rnd(k=1):
        return torch.rand((n, k), device=device)

    def logu(a, b, k=1):
        return (b / a) ** rnd(k) * a

    t = ((torch.arange(WIDTH, device=device) + 0.5) / R - SPAN / 2)[None, None, :]
    # Scattering and component width need not agree across subpulses.
    sig = logu(0.032, 1.3, 4)
    t0 = (rnd() - 0.5) * 5.0
    spread = logu(0.1, 2.4)
    offsets = torch.cat((0 * t0, (rnd(3) - 0.5) * 2 * spread), 1)
    amps = logu(0.12, 1.0, 4)
    on = (
        rnd(4) < torch.tensor([1.0, 0.55, 0.29, 0.12], device=device)[None, :]
    ).float()
    if difficulty == "single":
        on[:, 1:] = 0.0
    if difficulty == "pair":
        on[:, 1] = 1.0
        on[:, 2:] = 0.0
        amps[:, :2] = 0.6 + 0.4 * rnd(2)
        offsets[:, 1:2] = 0.35 + 0.75 * rnd()
        sig[:, :2] = 0.055 + 0.12 * rnd(2)
    if difficulty == "broad":
        sig = 0.9 + 1.35 * rnd(4)
    q = ((t - (t0 + offsets)[:, :, None]) / sig[:, :, None]).square()
    v = torch.exp(-0.5 * q) * amps[:, :, None] * on[:, :, None]
    tau = logu(0.012, 1.4) * (rnd() < 0.63)
    if difficulty == "pair":
        tau *= 0.12
    kt = torch.arange(WIDTH, device=device)[None, :] / R
    kernel = torch.exp(-kt / tau.clamp_min(0.001))
    kernel = kernel / kernel.sum(-1, keepdim=True)
    truth = torch.fft.irfft(
        torch.fft.rfft(v.sum(1), n=2 * WIDTH) * torch.fft.rfft(kernel, n=2 * WIDTH),
        n=2 * WIDTH,
    )[:, :WIDTH].clamp_min(0.0)
    # Limit the band of the predicted curve instead of training on super-fine spikes.
    pulse = F.avg_pool1d(F.pad(truth[:, None, :], (1, 1)), 3, stride=1).squeeze(1)
    width = logu(0.042, 2.35)
    if difficulty == "pair":
        width = 0.08 + 0.6 * rnd()
    # Allow within-band variation in blur and departures from a single known width.
    kernel = (
        weights(width * logu(0.67, 1.19), WIDTH) * 0.63
        + weights(width * logu(0.94, 1.6), WIDTH) * 0.37
    )
    val = blur(truth, kernel)
    sn = logu(10.0, 97.0)
    if difficulty == "pair":
        sn = 30 + 40 * rnd()
    gain = sn / val.norm(dim=1, keepdim=True).clamp_min(1e-6)
    signal = gain * val
    target = gain * pulse
    # Channel occupancy and gain variations recur at fixed residual phase.
    ph = (1 + 0.09 * torch.randn((n, 1, R), device=device)).clamp(0.6, 1.4)
    low = F.avg_pool1d(
        torch.randn((n, 1, WIDTH), device=device), 9, stride=1, padding=4
    ).squeeze(1)
    mean = (signal.reshape(n, -1, R) * ph).reshape(n, -1)
    y = mean + torch.randn_like(signal) + 0.24 * low
    return y, width[:, 0], target, signal, sn[:, 0]


class Unit(nn.Module):
    def __init__(self, n, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n, n, 5, dilation=dilation, padding=2 * dilation),
            nn.SiLU(),
            nn.Conv1d(n, n, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(n, n, 1),
        )

    def forward(self, x):
        return x + 0.45 * self.net(x)


class Recover(nn.Module):
    def __init__(self, hidden=40):
        super().__init__()
        self.entry = nn.Conv1d(7, hidden, 5, padding=2)
        self.body = nn.Sequential(
            *(Unit(hidden, k) for k in (1, 2, 4, 8, 16, 8, 4, 2, 1))
        )
        self.last = nn.Sequential(
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.SiLU(), nn.Conv1d(hidden, 1, 1)
        )
        self.last[-1].bias.data.fill_(-2.2)

    def forward(self, y, s, blind):
        clean = torch.where(blind[:, None], pool(y), y)
        # Precondition with a matched filter and a mild linear inverse.
        h = weights(s, y.shape[-1])
        matched = blur(clean, h.conj())
        pinv = blur(clean, h.conj() / (h.abs().square() + 0.05))
        env = matched.amax(-1, keepdim=True).clamp_min(0.8)
        m = torch.ones_like(clean)
        u = torch.stack(
            (
                clean / env,
                matched / env,
                pinv / env,
                (clean - matched) / env,
                1.0 / env * m,
                torch.log1p(s)[:, None] * m,
                blind.float()[:, None] * m,
            ),
            1,
        )
        z = self.entry(u)
        return F.softplus(self.last(self.body(z)).squeeze(1)) * env


def losses(p, t, s, signal):
    scale = t.square().sum(1).clamp_min(1e-8)
    l2 = (p - t).square().sum(1) / scale
    cos = 1 - (unit(p) * unit(t)).sum(1)
    recon = blur(p, weights(s, p.shape[1]))
    obs = (recon - signal).square().sum(1) / signal.square().sum(1).clamp_min(1e-8)
    return (l2 + 0.35 * cos + 0.25 * obs).mean()


def errors(pred, truth):
    return (1 - (unit(pred) * unit(truth)).sum(1)).mean().item()


def classical(y, s, ridge=0.06, iters=0):
    h = weights(s, y.shape[-1])
    pinv = blur(y, h.conj() / (h.abs().square() + ridge)).clamp_min(0)
    x = pinv
    z = x
    for j in range(iters):
        q = (z + 0.98 * blur(y - blur(z, h), h.conj()) - 0.98 * ridge * z).clamp_min(
            0.0
        )
        z = q + (j / (j + 3)) * (q - x)
        x = q
    return x


@torch.inference_mode()
def challenge(net, meter, n=256):
    dev = meter.device
    torch.manual_seed(143897)
    rows = []
    for mode in ("mixed", "single", "pair", "broad"):
        y, s, t, signal, snr = draw(n, dev, mode)
        blind = torch.zeros(n, device=dev, dtype=torch.bool)
        ys = y.reshape(n, -1, R).flip(-1).reshape_as(y)
        trials = {
            "timed": net(y, s, blind),
            "matched_blind": net(y, s, ~blind),
            "reverse": net(ys, s, blind),
            "pool": pool(y).clamp_min(0),
            "ridge": classical(y, s, 0.06),
            "nonnegative": classical(y, s, 0.018, 32),
        }
        item = {
            "mode": mode,
            "n": n,
            "cosine_loss": {k: errors(p, t) for k, p in trials.items()},
        }
        rows.append(item)
        print(
            mode, {k: round(z, 5) for k, z in item["cosine_loss"].items()}, flush=True
        )
        meter.step("check " + mode)
    return rows


def train(steps, device, seed, deadline, folder=None):
    prepare(seed)
    monitor = Meter(deadline=deadline, device=device)
    net = Recover().to(device)
    trainer = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.00012)
    decay = torch.optim.lr_scheduler.OneCycleLR(
        trainer, max_lr=0.0014, total_steps=steps, pct_start=0.1
    )
    n = 48
    report = {
        "steps": steps,
        "seed": seed,
        "batch": n,
        "designs": n * steps,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "parameters": sum(p.numel() for p in net.parameters()),
        "version": torch.__version__,
        "colab": 0,
        "start": datetime.now(timezone.utc).isoformat(),
        "weights": "none",
        "points": monitor.points,
        "program": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    print("Recover", report["parameters"], "parameters", flush=True)
    data = []
    try:
        for i in range(steps):
            y, s, t, signal, snr = draw(n, device)
            mask = torch.rand(n, device=device) < 0.30
            out = net(y, s, mask)
            loss = losses(out, t, s, signal)
            trainer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.35)
            trainer.step()
            decay.step()
            if i % 48 == 0 or i + 1 == steps:
                e = monitor.step(i + 1)
                if not torch.isfinite(loss):
                    raise ArithmeticError("nonfinite")
                data.append([i + 1, loss.item()])
                print(
                    i + 1,
                    round(e["wall"], 2),
                    round(loss.item(), 5),
                    e["temperature"],
                    e["reserved"] // 2**20,
                    flush=True,
                )
        net.eval()
        report["loss"] = data
        report["controls"] = challenge(net, monitor)
        if folder:
            weights_path = folder / "weights.npz"
            with weights_path.open("xb") as f:
                np.savez(
                    f,
                    **{
                        k: v.detach().cpu().numpy() for k, v in net.state_dict().items()
                    },
                )
            report["weights"] = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        monitor.step("end")
    finally:
        if folder:
            with (folder / "training.json").open(
                "x", encoding="utf-8", newline="\n"
            ) as f:
                json.dump(report, f, indent=2, sort_keys=True)
                f.write("\n")


def load_net(folder, device="cpu"):
    data = json.loads((folder / "training.json").read_bytes())
    path = folder / "weights.npz"
    assert data["weights"] == hashlib.sha256(path.read_bytes()).hexdigest()
    net = Recover()
    with np.load(path, allow_pickle=False) as f:
        net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    return net.to(device).eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1440)
    p.add_argument("--seed", type=int, default=372159)
    p.add_argument("--seconds", type=int, default=400)
    p.add_argument("--save")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    folder = None
    if args.save:
        if not args.save.isidentifier():
            raise ValueError("use a new folder name")
        folder = HERE / args.save
        folder.mkdir()
    train(args.steps, "cpu" if args.cpu else "cuda", args.seed, args.seconds, folder)
