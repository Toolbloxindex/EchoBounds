"""Independent, one-thread development check. Python 3.10+ and NumPy only."""
import os
for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

NAMES = "FRB20181231C FRB20190102A FRB20190106B FRB20181221A FRB20190110A FRB20181221B FRB20181220A FRB20181209A".split()
T = .00098304
Q = 16
N = 48*Q
GRID = T/Q
K = 96
BANDS = {"all": slice(0, 96), "coarse": slice(0,24), "high": slice(24,96),
         "first": slice(24,48), "second": slice(48,96)}
SETTINGS = ("interleaved", "coarseDM", "otherK", "low_high")
METHODS = ["timed", "pool", "smooth_pool", "inverse_pool", "blind", "staggered", "smooth",
           "ridge", "positive_5", "positive_18", "positive_60", "positive_160", "gaussian",
           "catalog", "reverse", "scramble", "noise", "empty"]


def inputs(root, name):
    assert name in NAMES
    return (root/f"{name}.npz", root/"power"/f"{name}.npz",
            root/"predictions"/f"{name}_matched.npz")


def from_file(path, keys):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in keys}


def join(f, centers):
    # All low-rate channels inside a high-rate channel footprint.
    g = np.sort(centers)
    index = np.searchsorted(g, f)
    d = np.minimum(abs(f-g[np.maximum(0,index-1)]), abs(f-g[np.minimum(index,len(g)-1)]))
    return d <= 400/2048 + 1e-8


def compare_coarse(a, centers):
    use = join(a["f"], centers)
    assert abs(float(a["step"])/T-1) < 1e-4
    noise = a["noise"]
    use &= (noise[1] > 0) & np.all(np.isfinite(noise), axis=0)
    use &= np.all(np.isfinite(a["fit"]), axis=1) & np.all(np.isfinite(a["y"]), axis=1)
    f = a["f"][use]
    z = (a["y"][use]-noise[0,use,None])/noise[1,use,None]
    weights = np.maximum(0., np.sum(a["fit"][use], axis=1)/noise[1,use])
    if not np.any(weights):
        weights = np.ones_like(weights)
    weights = np.minimum(weights, np.percentile(weights[weights>0],95))
    w2 = weights @ weights
    steps = (a["delay"][use]-np.min(a["delay"][use]))/float(a["step"])
    assert np.min(steps)>=0 and np.max(steps)<1.001
    bins = np.minimum((steps*Q).astype(int),Q-1)
    # Approximate uniform residual smearing within a 400/16384 MHz channel.
    smear = 2*float(a["dmc"])*float(a["dm"])*(400/16384)/(f**3*T)
    coadd = weights@z / w2
    pooled = np.interp(np.arange(N)/Q, np.arange(48), coadd, period=48)
    grouped = np.array_split(np.argsort(smear), 4)
    h = np.fft.rfftfreq(N)*Q
    filt, p, rhs = [], [], []
    for group in grouped:
        # A median-width rectangle followed by a one-tick integration.
        filt.append(np.sinc(h*np.median(smear[group]))*np.sinc(h))
        p.append(np.bincount(bins[group], weights=weights[group]**2,minlength=Q)/w2)
        r = np.zeros((Q,48))
        np.add.at(r,bins[group],z[group]*weights[group,None]/w2)
        rhs.append(r.T)
    p = np.asarray(p)
    rhs = np.asarray(rhs)
    filt = np.asarray(filt)
    assert abs(p.sum()-1)<1e-8
    phase_mix = p / np.maximum(1e-20,p.sum(axis=1,keepdims=True))

    def solve(suppress):
        # Gradient of weighted quadratic, same regularization for both fits.
        # With phases suppressed marginalize the forward model over their
        # empirical distribution per smear group. No per-bin flux data remain.
        obs = (phase_mix[:,None,:]*rhs.sum(axis=2,keepdims=True)) if suppress else rhs
        diff, ridge = .35, .02
        lipschitz = Q*np.max(p,axis=1).sum() + 4*diff + ridge
        base = np.zeros(N)
        trial = base.copy()
        for i in range(160):
            v = np.fft.irfft(filt*np.fft.rfft(trial),n=N,axis=1).reshape(4,48,Q)
            if suppress:
                v = np.sum(v*phase_mix[:,None,:],axis=2,keepdims=True)
            errors = p[:,None,:]*v-obs
            grad = Q*np.fft.irfft((np.fft.rfft(errors.reshape(4,N),axis=1)*filt).sum(axis=0),n=N)
            grad += ridge*trial + diff*(2*trial-np.roll(trial,1)-np.roll(trial,-1))
            next_x = np.maximum(0.,trial-grad/lipschitz)
            trial = next_x + (i/(i+3))*(next_x-base)
            base = next_x
        return base

    return {"coadd16":np.maximum(pooled,0.),"nnls_phase":solve(False),"nnls_fold":solve(True)}, {
        "coarse_n":int(use.sum()),"coarse_neff":float(w2**2/np.sum(weights**4)),
        "phase_buckets":int(np.sum(p.sum(axis=0)>0)),
        "smear_tick_median":float(np.median(smear))}


def register(a,b,setting):
    """Align the high-rate band. Do not rank channels by resemblance to a forecast."""
    f = b["f"]
    high = b["power"]
    dt = float(b["dt"])
    assert abs(2*dt-GRID)<1e-12
    dmc = 4148.808 if setting=="otherK" else float(a["dmc"])
    dm = float(a["dm"]) if setting=="coarseDM" else float(b["dm"])
    t = b["t"] - dmc*dm/f**2
    t = (t-np.median(t))/dt
    valid = np.isfinite(high)
    lo = np.argmax(valid,axis=1)
    hi = high.shape[1]-1-np.argmax(valid[:,::-1],axis=1)
    # Exclude invalid support and isolated extreme start/end times (>8 MAD).
    good = ((hi-lo+1)==valid.sum(axis=1)) & (valid.sum(axis=1)>2*N)
    for endpoint in (t+lo,t+hi):
        center = np.median(endpoint)
        scale = np.median(abs(endpoint-center))
        good &= abs(endpoint-center) <= max(8*scale,2)
    start = int(np.ceil(np.max((t+lo)[good])))
    stop = int(np.floor(np.min((t+hi)[good])))
    nt = (stop-start+1)//2
    assert nt>N
    grid = start+np.arange(2*nt)
    halves = np.zeros((2,nt))
    counts = [0,0]
    sorted_idx = np.flatnonzero(good)
    sorted_idx = sorted_idx[np.argsort(f[sorted_idx])]
    for k,j in enumerate(sorted_idx):
        row = np.asarray(high[j,lo[j]:hi[j]+1],dtype=float)
        offset = np.median(row)
        s = np.median(abs(np.diff(row))) / .9538725524
        if not (np.isfinite(s) and s>0):
            continue
        aligned = np.interp(grid-(t[j]+lo[j]),np.arange(len(row)),row)
        revised = ((aligned[::2]+aligned[1::2])/2-offset)/s
        side = int(k>=len(sorted_idx)//2) if setting=="low_high" else k%2
        halves[side] += revised
        counts[side] += 1
    assert min(counts)>=20
    halves /= np.array(counts)[:,None]
    return halves, {"kept":sum(counts),"excluded":len(f)-sum(counts),"length":nt}


def window(train):
    # Search for a trigger only in the training channels.
    x = train - np.median(train)
    s = np.r_[0,np.cumsum(x)]
    proposals = []
    for w in [4,16,64]:
        z = (s[w:]-s[:-w])/np.sqrt(w)
        i = int(z.argmax())
        proposals.append((z[i],i+w//2,w))
    score, center, width = max(proposals)
    start = int(np.clip(center-N//2,0,len(train)-N))
    return start,center,width


def energies(a):
    return np.sum(np.abs(a)**2,axis=-1)


def spectrum(y):
    return np.fft.rfft(y,axis=-1)[...,1:K+1]


def fit(P, Y):
    """Fit one nonnegative gain and one cyclic lag per candidate on training data."""
    m = N*4
    c = P.conj()*Y
    # Positive harmonics only. The matching real score's negative frequencies
    # are supplied by irfft. The zero and Nyquist terms are excluded.
    corr = np.fft.irfft(np.pad(c,((0,0),(1,0))),n=m,axis=1)
    shifts = np.argmax(corr, axis=1)
    wave = np.arange(1,K+1)/m
    shifted = P*np.exp(-2j*np.pi*shifts[:,None]*wave[None,:])
    power = energies(shifted)
    alpha = np.maximum(0., (shifted.conj()*Y).real.sum(axis=1))/np.maximum(power,1e-24)
    return shifted*alpha[:,None],shifts/4


def score(name,a,b,pred,setting):
    halves, info = register(a,b,setting)
    P = spectrum(np.stack(list(pred.values())))
    estimates = []
    checks = []
    for train in (0,1):
        left,center,width = window(halves[train])
        other = 1-train
        Y,Z = spectrum(halves[[train,other],left:left+N])
        fitted, shift = fit(P,Y)
        power = energies(Z)
        fold = {"center":center,"width":width,"left":left}
        results = {}
        for band,ii in BANDS.items():
            yy,zz,xx = Y[ii],Z[ii],fitted[:,ii]
            cross = (yy.conj()*zz).real.sum()
            fold["coherence_"+band] = cross/np.sqrt(energies(yy)*energies(zz))
            fold["signal_"+band] = cross/power
            results[band] = (2*(xx.conj()*zz).real.sum(axis=1)-energies(xx))/power
        assert np.allclose(results["all"],results["high"]+results["coarse"])
        assert np.allclose(results["high"],results["first"]+results["second"])
        assert np.max(results["all"])<=1.00000001
        results["train_all"] = 1-energies(Y-fitted)/energies(Y)
        results["shift"] = left+shift
        estimates.append(results)
        checks.append(fold)
    out = []
    for i, method in enumerate(pred):
        row = dict(name=name,setting=setting,method=method)
        for key in list(BANDS)+["train_all"]:
            row[key] = float(np.mean([r[key][i] for r in estimates]))
        row["high_0"] = float(estimates[0]["high"][i])
        row["high_1"] = float(estimates[1]["high"][i])
        ds = estimates[0]["shift"][i]-estimates[1]["shift"][i]
        row["lag_disagreement_ms"] = float(abs((ds+N/2)%N-N/2)*GRID*1e3)
        out.append(row)
    for k in checks[0]:
        if k.startswith(("coherence","signal")):
            info[k] = float(np.mean([q[k] for q in checks]))
    info["trigger_difference_ms"] = abs(checks[0]["center"]-checks[1]["center"])*GRID*1e3
    return out,info


def stats(x):
    x = np.asarray(x)
    omit = (x.sum()-x)/(len(x)-1)
    return dict(mean=float(np.mean(x)),median=float(np.median(x)),positive=int((x>0).sum()),
                loo_min_mean=float(omit.min()),loo_max_mean=float(omit.max()))


def summary(rows):
    out = []
    for setting in SETTINGS:
        methods = list(dict.fromkeys(r["method"] for r in rows))
        for band in BANDS:
            table = {m:np.array([r[band] for r in rows if r["setting"]==setting and r["method"]==m])
                     for m in methods}
            for m in methods:
                assert len(table[m])==len(NAMES)
                vals = stats(table[m])
                delta = stats(table["timed"]-table[m])
                out.append(dict(setting=setting,band=band,method=m,**vals,
                    **{"timed_minus_"+k:v for k,v in delta.items()}))
    return out


def write(folder, name, rows):
    with (folder/name).open("w",encoding="utf-8",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    if not __debug__:
        raise SystemExit("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    rows,qa,digests=[],[],[]
    for name in NAMES:
        a,b,p=inputs(args.source,name)
        digests.append(dict(name=name, **{k:sha256(f.read_bytes()).hexdigest()
                     for k,f in zip(("coarse","high","forecast"),(a,b,p))}))
        coarse=from_file(a,["y","fit","f","noise","dmc","dm","delay","step"])
        high=from_file(b,["t","dt","dm","f","power"])
        pred=from_file(p,METHODS)
        assert all(v.shape==(N,) and np.all(np.isfinite(v)) for v in pred.values())
        extra,info=compare_coarse(coarse,high["f"])
        pred.update(extra)
        for setting in SETTINGS:
            scored,summary_row=score(name,coarse,high,pred,setting)
            rows.extend(scored)
            qa.append(dict(name=name,setting=setting,**info,**summary_row))
        print("checked",name,flush=True)
    totals=summary(rows)
    write(args.out,"scores.csv",rows)
    write(args.out,"summary.csv",totals)
    write(args.out,"checks.csv",qa)
    write(args.out,"inputs.csv",digests)
    print("NumPy",np.__version__,"cases",len(NAMES),"rows",len(rows),"summary",len(totals))
    print("primary high-band method, mean, median, positive, timed wins against it")
    for v in totals:
        if v["setting"]=="interleaved" and v["band"]=="high":
            print(v["method"],round(v["mean"],5),round(v["median"],5),
                  v["positive"],v["timed_minus_positive"])


if __name__=="__main__":
    main()
