"""Independent FRB optical-depth quadrature, Python 3.10+ and NumPy.

Pass the directory of the two published, unmodified structured NPY arrays.
No other input files, imports of third-party research code, or network access.
"""
import os
for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
from hashlib import sha256
from pathlib import Path
import math
import numpy as np


DIGESTS = {
    "chimefrbcat2_unique_first_repeaters.npy": "5021479d8035ac8149c08f04ca4547a6e07333a672fdbd98d86dbc517b1aaca1",
    "chimefrbcat2_unique_non_repeater.npy": "93c758245821ca0d4d17b051a27be6ba8533477f3581b796e35ec48c2dc76ff4",
}
TICK = 0.98304  # milliseconds
K0 = 4000 * 6.67e-11 * 1.9891e30 / 299792458**3  # 4 G Msun / c^3, in ms
DM = 0.2621
MATTER = 0.3111
RADIATION = 2.47297533e-5 * (1 + 0.22710731766*3.046) / 0.6766**2
POISSON = -math.log(0.05)


def read(folder):
    columns = []
    for name, hexdigest in DIGESTS.items():
        path = folder / name
        assert sha256(path.read_bytes()).hexdigest() == hexdigest
        data = np.load(path, allow_pickle=False)
        x = np.array([data[k] for k in ("dm_exc_ymw16", "width_fitb", "snr_fitb")])
        ok = np.isfinite(x[2]) & (x[2] > 0)
        assert np.all(np.isfinite(x[:, ok])) and np.all(x[:, ok] > 0)
        print(name, "total", len(data), "kept", int(ok.sum()))
        columns.append(x[:, ok])
    dm, width, snr = np.hstack(columns)
    delta = (dm - 855)**2 + 3420*(dm - 200)
    assert np.min(delta) > 0
    z = ((dm-855) + np.sqrt(delta)) / 1710
    low = z <= 0
    z[low] = .001
    ratio = snr/10
    print("retained", len(dm), "snr<=10", int((ratio<=1).sum()), "z floors", int(low.sum()))
    print("max z", z.max(), "max flux ratio", ratio.max(),
          "retained widths below tick", int((width*1000 < TICK).sum()))
    assert np.allclose((855*z + 200/(1+z))[~low], dm[~low], atol=1e-10)
    take = ratio > 1
    return z[take], 1000*width[take], np.log(ratio[take])/2, low[take]


def inv_e(z, radiation):
    u = 1+z
    return 1/np.sqrt((MATTER + radiation*u)*u**3 + (1-MATTER-radiation))


def rule(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x+1)/2, w/2


def chi(z, radiation):
    # Dimensionless line-of-sight comoving distance, H0/c times distance.
    # Integrate after v=log(1+z) for smooth high-redshift behavior.
    length = np.log1p(z)
    total = np.zeros_like(length)
    for x, w in zip(*rule(22)):
        zp = np.expm1(length*x)
        total += w*(1+zp)*inv_e(zp, radiation)
    return length*total


def delay_shape(y):
    return y*np.sqrt(1 + .25*y*y) + 2*np.arcsinh(.5*y)


def inverse_delay(h):
    # H' = sqrt(y^2+4). Both starts majorize the nonnegative root.
    y = np.minimum(h/2, np.sqrt(2*h))
    for _ in range(6):
        y -= (delay_shape(y)-h)/np.sqrt(y*y+4)
    assert np.max(np.abs(delay_shape(y)-h)/(1+h), initial=0) < 2e-14
    return y


def primitive(y):
    # Integral of 2y H(y) from zero through y.
    sq = y*y
    return y*(sq-2)*np.sqrt(sq+4)/4 + 2*(sq+1)*np.arcsinh(y/2)


def ramp_area(ymin, ymax, one, two, scale, check):
    # Integrate efficiency against d(y^2). Clip the two ramp endpoints.
    lo = np.clip(one, ymin, ymax)
    hi = np.clip(two, ymin, ymax)
    full = ymax**2-hi**2
    ramp = scale*(primitive(hi)-primitive(lo))-(hi**2-lo**2)
    if check:
        # Independent direct integration in y rather than evaluating primitive.
        direct = np.zeros_like(ramp)
        for x, w in zip(*rule(12)):
            y = lo + x*(hi-lo)
            direct += w*2*y*(hi-lo)*(scale*delay_shape(y)-1)
        assert np.max(np.abs(direct-ramp), initial=0) < 2e-12
    assert np.min(ramp, initial=0) > -2e-12
    return full + np.maximum(0, ramp)


def inverse_gaussian_v(u):
    # v solves sinh(2v)/2-v=u, where u=log(R)/2.
    lo = np.zeros_like(u)
    hi = np.full_like(u, 3.)
    assert np.all(np.sinh(2*hi)/2-hi >= u)
    for _ in range(48):
        mid = (lo+hi)/2
        ok = np.sinh(2*mid)/2-mid > u
        lo, hi = np.where(ok, lo, mid), np.where(ok, mid, hi)
    return (lo+hi)/2


def gaussian_cut(width, scale, vmax):
    # For equal Gaussians of sigma=width the lower impact must also pass
    # scale*(u+sinh(u))>2*width*cosh(v). This is only a necessary condition.
    lo = np.zeros_like(scale)
    hi = np.broadcast_to(vmax, scale.shape)
    for _ in range(43):
        v = (lo+hi)/2
        u = np.sinh(2*v)/2-v
        ok = scale*(u+np.sinh(u)) > 2*width*np.cosh(v)
        lo, hi = np.where(ok, lo, v), np.where(ok, v, hi)
    return 2*np.sinh((np.sinh(2*hi)/2-hi)/2)


def integrate(sample, mass, n, radiation=RADIATION, check=False, gauss=True):
    zs, width, umax, low = sample
    ymax = 2*np.sinh(umax/2)
    vmax = inverse_gaussian_v(umax)
    assert np.max(ymax) < 6
    factor = K0*mass
    max0 = factor*(umax+np.sinh(umax))
    cs = chi(zs, radiation)
    # Split the outer integral wherever maximum attainable delay crosses a threshold.
    breaks = [np.zeros_like(zs), zs]
    for threshold in (width, TICK, 2*TICK, 2*width*np.cosh(vmax)):
        breaks.append(np.clip(threshold/max0-1, 0, zs))
    grid = np.sort(np.stack(breaks), axis=0)
    x, w = rule(n)
    # Columns: paper, phase ceiling, Gaussian continuous, Gaussian and phase,
    # hard one-tick cut, hard two-tick cut.
    result = np.zeros((len(zs), 6))
    for left, right in zip(grid[:-1], grid[1:]):
        use = (right > left) & (max0*(1+right) > width)
        if not np.any(use):
            continue
        length = (right-left)[use, None]
        zl = left[use, None] + length*x
        cl = chi(zl, radiation)
        jac = (1.5*DM)*length*w*(1+zl)*inv_e(zl, radiation)*cl*(1-cl/cs[use, None])
        assert np.all(jac > 0)
        scale = factor*(1+zl)
        yhi = ymax[use, None]
        wi = width[use, None]
        base = np.minimum(yhi, inverse_delay(wi/scale))
        one = np.minimum(yhi, inverse_delay(TICK/scale))
        two = np.minimum(yhi, inverse_delay(2*TICK/scale))
        nominal = yhi**2-base**2
        phase = ramp_area(base, yhi, one, two, scale/TICK, check)
        gmin = (np.clip(gaussian_cut(wi, scale, vmax[use, None]), base, yhi)
                if gauss else base)
        ga = yhi**2-gmin**2
        ga_phase = ramp_area(gmin, yhi, one, two, scale/TICK, False)
        hard1 = yhi**2-np.maximum(base, one)**2
        hard2 = yhi**2-np.maximum(base, two)**2
        assert np.all(phase <= hard1+1e-11) and np.all(phase >= hard2-1e-11)
        assert np.all(ga_phase <= phase+1e-11) and np.all(ga_phase <= ga+1e-11)
        for i, area in enumerate((nominal, phase, ga, ga_phase, hard1, hard2)):
            result[use, i] += np.sum(jac*area, axis=1)
    return result


def main():
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--masses", nargs="+", type=float, default=[30, 100, 10000])
    parser.add_argument("--orders", nargs="+", type=int, default=[12, 24, 48])
    opts = parser.parse_args()
    if any(n < 2 for n in opts.orders) or any(m <= 0 or not math.isfinite(m) for m in opts.masses):
        parser.error("Use positive finite masses and at least two quadrature nodes.")
    print("NumPy", np.__version__, "K0_ms", K0, "radiation", RADIATION, "tick_ms", TICK)
    sample = read(opts.folder)
    zs, widths, umax, low = sample
    print("ratio >1", len(zs), "floor among them", int(low.sum()))
    for mass in opts.masses:
        print("\nM", mass, "nominal, phase, gaussian, gaussian_phase, step1, step2")
        prev = None
        for n in opts.orders:
            rows = integrate(sample, mass, n, check=(n==opts.orders[0]))
            total = rows.sum(axis=0)
            print("n", n, *(f"{v:.11f}" for v in total))
            if prev is not None:
                print("max_change", f"{np.max(np.abs(total-prev)):.3g}")
            prev = total
        for label, x in zip(("nominal","phase","gaussian","gaussian_phase"), total[:4]):
            print(label, f"fraction={x/total[0]:.10f}", f"f95={POISSON/x:.10f}", f"one={1/x:.10f}")
        print("drop low DM", *(f"{x:.11f}" for x in rows[~low].sum(axis=0)[:2]))
        print("largest source contribution fraction",
              *(f"{x:.7f}" for x in (rows.max(axis=0)/total)[:2]))
        print("z>2 contribution fraction",
              *(f"{x:.7f}" for x in (rows[zs>2].sum(axis=0)/total)[:2]))
        no_rad = integrate(sample, mass, opts.orders[min(1,len(opts.orders)-1)],
                           radiation=0., gauss=False).sum(axis=0)
        print("omit radiation", *(f"{x:.11f}" for x in no_rad[:2]))


if __name__ == "__main__":
    main()
