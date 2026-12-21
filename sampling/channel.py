"""Simulation-only multiple-band pulse recovery. No observational file reader."""

from neural import np, torch, nn, F, Unit, prepare, R, Meter
from pathlib import Path
import time, json, argparse, hashlib
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
G = 4
T = 24
N = T * R
BATCH = 48
STEPS = 3072
SEED = 297755
SOURCES = ("neural.py", "channel.py")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def norm(q):
    return torch.linalg.vector_norm(q, dim=-1, keepdim=True)


def uniform(n, k, device):
    return torch.rand(n, 1, k, device=device)


def kernel(s, n):
    """Normalized rectangular exposure and rectangular dispersion in Fourier space."""
    f = torch.fft.rfftfreq(n, device=s.device, dtype=s.dtype) * R
    return torch.sinc(f) * torch.sinc(f * s[:, :, None])


def response(v, h):
    return torch.fft.irfft(h * torch.fft.rfft(v), n=v.shape[-1])


@torch.no_grad()
def draw(n, device, mode="mixed"):
    def u(k=1):
        return uniform(n, k, device)

    def logu(a, b, k=1):
        return a * (b / a) ** u(k)

    def noise(*shape):
        return torch.randn(*shape, device=device)

    start = (u() - 0.5) * 5.0
    k = 3
    # Four ordered chunks of equal bandwidth, with a variable center and span.
    g = (torch.arange(G, device=device)[None, :, None] + 0.5) / G - 0.5
    band = 1 + g * logu(0.024, 0.55)
    smear = logu(0.06, 2.4) / band**3
    sigma = logu(0.036, 1.8, k)
    scatter = logu(0.02, 1.65) * (u() < 0.58)
    offsets = (2 * u(k) - 1) * logu(0.13, 4.0)
    offsets[:, :, 0] = 0.0
    on = u(k) < torch.tensor([1.0, 0.51, 0.19], device=device)
    amps = logu(0.14, 1.0, k)
    amp_pos = (u(k) - 0.5) * 1.6
    spectral_width = logu(0.17, 2.2, k)
    # A pulse can drift across the recorded band, including a common DM error.
    drift = (2 * u(k) - 1) * logu(0.015, 1.55, k)
    if mode == "single":
        on[..., 1:] = False
    if mode == "sharp":
        sigma = logu(0.036, 0.16, k)
        scatter *= 0.05
        drift *= 0.1
    if mode == "wide":
        sigma = logu(1.1, 2.2, k)
    if mode == "pairs":
        on[..., 1] = True
        on[..., 2] = False
        sigma = logu(0.048, 0.18, k)
        scatter *= 0.08
        amps = 0.7 + 0.3 * u(k)
        offsets[..., 1:2] = 0.34 + 0.87 * u()
        drift *= 0.04
        spectral_width += 1.0
        smear = (0.09 + 0.61 * u()) / band**3
    if mode == "sweep":
        drift = (1.0 + 2.0 * u(k)) * torch.sign(u(k) - 0.5)
    arrival = start + offsets + drift * g
    shape = -0.5 * ((g - amp_pos) / spectral_width) ** 2
    shape = torch.exp(shape - shape.amax(1, keepdim=True))
    a = shape * amps * on
    t = (torch.arange(N, device=device) + 0.5) / R - T / 2
    p = torch.exp(-0.5 * ((t - arrival[:, :, :, None]) / sigma[:, :, :, None]) ** 2)
    src = (p * a[:, :, :, None]).sum(2)
    order = -3.0 - 2 * u()
    tau = scatter * band**order
    tail = torch.exp(
        -torch.arange(N, device=device)[None, None, :] / (R * tau.clamp_min(0.002))
    )
    tail = tail / tail.sum(2, keepdim=True)
    truth = torch.fft.irfft(
        torch.fft.rfft(src, n=2 * N) * torch.fft.rfft(tail, n=2 * N), n=2 * N
    )[:, :, :N].clamp_min(0)
    # Flux weighting across receivers, no target information passed to the estimator.
    gain = torch.exp(0.2 * noise(n, G, 1))
    v = truth * gain
    inc = smear[:, :, 0]
    h = 0.5 * kernel(inc * 0.874, N) + 0.5 * kernel(inc * 1.135, N)
    signal = response(v, h)
    snr = logu(9.0, 108.0)
    if mode == "faint":
        snr = logu(5.0, 11.0)
    if mode == "pairs":
        snr = logu(31.0, 83.0)
    if mode == "noise":
        snr *= 0
    if mode == "mixed":
        snr = snr * (u() > 0.04)
    scale = snr / norm(signal.sum(1, keepdim=True) / G**0.5).clamp_min(1.0e-6)
    signal = scale * signal
    y0 = (truth * scale).sum(1) / G**0.5
    target = F.avg_pool1d(y0[:, None], 3, stride=1, padding=1)[:, 0]
    # Bandpass ripple, timing-dependent sensitivity and mildly correlated noise.
    phase_gain = (1 + logu(0.027, 0.27) * noise(n, G, R)).clamp(0.4, 1.65)
    noisy = (signal.reshape(n, G, T, R) * phase_gain[:, :, None]).reshape(n, G, N)
    var = (1 + logu(0.018, 0.19) * noise(n, G, R)).clamp(0.4, 1.65)
    e = (noise(n, G, T, R) * var[:, :, None]).reshape(n, G, N)
    e = e + 0.25 * F.avg_pool1d(noise(n, G, N), 7, stride=1, padding=3)
    y = noisy + e
    return y, inc, target, snr.reshape(n)


class Invert(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.entry = nn.Conv1d(G * 4 + 5, width, 5, padding=2)
        self.body = nn.Sequential(
            *(Unit(width, i) for i in [1, 2, 4, 8, 16, 32, 8, 4, 2, 1])
        )
        self.exit = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2), nn.SiLU(), nn.Conv1d(width, 1, 1)
        )
        self.exit[-1].bias.data.fill_(-3.7)

    def forward(self, y, s, blind):
        b, g, n = y.shape
        # Occupancy-matched ablation receives all bands and no within-frame ordering.
        folded = (
            y.reshape(b, g, n // R, R)
            .mean(3, keepdim=True)
            .expand(-1, -1, -1, R)
            .reshape(b, g, n)
        )
        a = torch.where(blind[:, None, None], folded, y)
        h = kernel(s, n)
        matched = response(a, h)
        inverse = response(a, h / (h.square() + 0.056))
        mix = matched.sum(1, keepdim=True) / G**0.5
        env = mix.amax(2, keepdim=True).clamp_min(1.2)
        ones = torch.ones_like(mix)
        x = torch.cat(
            [
                a / env,
                matched / env,
                inverse / env,
                torch.log1p(s)[:, :, None] * ones,
                mix / env,
                inverse.sum(1, keepdim=True) / (G**0.5 * env),
                a.sum(1, keepdim=True) / (G**0.5 * env),
                ones / env,
                blind.float()[:, None, None] * ones,
            ],
            1,
        )
        out = self.exit(self.body(self.entry(x)))
        return (F.softplus(out) * env)[:, 0]


def relative(v, t):
    return (v - t).square().sum(1) / t.square().sum(1).clamp_min(40.0)


def cosine(v, t):
    return (v * t).sum(1) / (
        norm(v).squeeze(1).clamp_min(1.0e-5) * norm(t).squeeze(1).clamp_min(1.0e-5)
    )


def loss(v, t):
    delta = relative(v, t)
    c = cosine(v, t)
    # Silence examples have the same baseline objective and no cosine penalty.
    a = F.avg_pool1d(v[:, None], 7, stride=1, padding=3)[:, 0]
    b = F.avg_pool1d(t[:, None], 7, stride=1, padding=3)[:, 0]
    total = (
        0.7 * delta
        + 0.3 * relative(a, b)
        + 0.3 * torch.where(t.amax(1) > 0, 1 - c, 0.0)
    )
    return total.clamp_min(1.0e-6).sqrt().mean()


@torch.no_grad()
def challenge(net, meter, n=192):
    from neural import classical

    prepare(149916)
    device = meter.device
    report = {}
    for mode in (
        "mixed",
        "single",
        "pairs",
        "wide",
        "sharp",
        "sweep",
        "faint",
        "noise",
    ):
        vals = []
        for i in range(0, n, 48):
            y, s, t, snr = draw(min(48, n - i), device, mode)
            blind = snr < 0
            raw = net(y, s, blind)
            folded = net(y, s, ~blind)
            reverse = net(y.reshape(len(y), G, -1, R).flip(-1).reshape_as(y), s, blind)
            simple = classical(y.sum(1) / G**0.5, s.mean(1), 0.060, 40)
            waves = (raw, folded, reverse, simple)
            # Blank cases quantify how much positive energy a prior invents in units of noise.
            if mode == "noise":
                metric = [norm(v).squeeze(1) for v in waves]
            else:
                metric = [
                    (1.0 - cosine(v, t).clamp(0, 1).square())[snr > 0] for v in waves
                ]
            vals.append(torch.stack(metric, dim=1).cpu().numpy())
        mat = np.concatenate(vals)
        report[mode] = dict(
            n=len(mat),
            average=dict(
                zip(("bands", "blind", "reverse", "positive"), mat.mean(0).tolist())
            ),
            median=dict(
                zip(
                    ("bands", "blind", "reverse", "positive"),
                    np.median(mat, 0).tolist(),
                )
            ),
        )
        print(
            mode,
            {k: round(v, 5) for k, v in report[mode]["average"].items()},
            flush=True,
        )
        meter.step("check " + mode)
    return report


def train(seed, steps, device, seconds, folder=None, pace=False):
    meter = Meter(deadline=seconds, device=device)
    prepare(seed)
    net = Invert().to(device)
    params = sum(p.numel() for p in net.parameters())
    label = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print("Device", label, "parameters", params, flush=True)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.00076, betas=(0.9, 0.98), weight_decay=0.0005
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.00084,
        total_steps=steps,
        pct_start=0.09,
        final_div_factor=10.0,
        cycle_momentum=False,
    )
    report = dict(
        start=datetime.now(timezone.utc).isoformat(),
        parameters=params,
        device=label,
        version=str(torch.__version__),
        program={k: digest(HERE / k) for k in SOURCES},
        seed=seed,
        steps=steps,
        batch=BATCH,
        points=meter.points,
        learning=[],
        paced=pace,
    )
    for i in range(steps):
        y, s, t, snr = draw(BATCH, device)
        blind = torch.rand(len(y), device=device) < 0.28
        out = net(y, s, blind)
        score = loss(out, t)
        opt.zero_grad(set_to_none=True)
        score.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.8, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if (i + 1) % 32 == 0 or i in (0, steps - 1):
            p = meter.step("step " + str(i + 1))
            report["learning"].append(float(score.item()))
            print(
                f"Train {i + 1} loss {score.item():.6f} wall {p['wall']:.2f} peak {p['reserved']} C {p['temperature']:.1f}",
                flush=True,
            )
            if pace and device == "cuda" and p["temperature"] >= 66:
                time.sleep(min(14.0, 0.52 * (p["temperature"] - 65) ** 1.55))
        elif pace:
            time.sleep(0.02)
    net.eval()
    report["tests"] = challenge(net, meter, 192 if steps > 100 else 4)
    if folder is not None:
        restore = folder / "final.npz"
        with restore.open("xb") as f:
            np.savez(
                f, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
            )
        report["weights"] = digest(restore)
    p = meter.step("end")
    if folder is not None:
        with (folder / "training.json").open("x", encoding="utf8", newline="\n") as f:
            json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
        print(f"Training complete {report['weights']} {p['wall']:.3f}", flush=True)
    return report


def load(directory):
    meta = json.loads((directory / "training.json").read_bytes())
    file = directory / "final.npz"
    assert digest(file) == meta["weights"]
    assert meta["program"] == {k: digest(HERE / k) for k in SOURCES}
    net = Invert()
    with np.load(file, allow_pickle=False) as ckpt:
        net.load_state_dict({k: torch.from_numpy(ckpt[k]) for k in ckpt.files})
    return net.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--save")
    parser.add_argument("--pace", action="store_true")
    parser.add_argument("--seconds", type=int, default=540)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    folder = None
    if args.save:
        assert args.save.isidentifier()
        folder = HERE / args.save
        folder.mkdir(exist_ok=False)
    train(
        args.seed,
        args.steps,
        "cpu" if args.cpu else "cuda",
        args.seconds,
        folder,
        args.pace,
    )
