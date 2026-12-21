"""Post hoc noise-separation and pulse controls. See FOLLOWUP.md."""
from check import (np,Path,argparse,NAMES,METHODS,inputs,from_file,join,
                   T,Q,N,K,GRID,BANDS,compare_coarse,register,window,
                   spectrum,fit,energies,stats,write)

SIGMA = np.geomspace(.05,4,18)
TAIL = np.array([0.,.10,.25,.5,1.,2.,4.])


def gaussian(sig):
    t = np.minimum(np.arange(N), N-np.arange(N))/Q
    return np.exp(-.5*(t/sig)**2)


def shapes():
    bank = []
    for sig in SIGMA:
        base = gaussian(sig)
        for t in TAIL:
            if t==0:
                bank.append(base)
            else:
                kernel = np.exp(-np.arange(N)/(Q*t))
                bank.append(np.fft.irfft(np.fft.rfft(kernel)*np.fft.rfft(base),n=N))
    p = np.array(bank)
    assert np.min(p)>-1e-10
    return p/np.maximum(np.max(p,axis=1,keepdims=True),1e-12)


BANK = shapes()


def matched_channels(a,b,side):
    # Rebuild the same high-rate split, conditioning only on time metadata and support.
    f = b["f"]
    high = b["power"]
    dt = float(b["dt"])
    t = b["t"] - float(a["dmc"])*float(b["dm"])/f**2
    t = (t-np.median(t))/dt
    valid = np.isfinite(high)
    lo = np.argmax(valid,axis=1)
    hi = high.shape[1]-1-np.argmax(valid[:,::-1],axis=1)
    good = ((hi-lo+1)==valid.sum(axis=1)) & (valid.sum(axis=1)>2*N)
    for endpoint in (t+lo,t+hi):
        center = np.median(endpoint)
        scale = np.median(abs(endpoint-center))
        good &= abs(endpoint-center)<=max(8*scale,2)
    order = np.flatnonzero(good)
    order = order[np.argsort(f[order])]
    train = f[order[side::2]]
    test = f[order[1-side::2]]
    cf = a["f"]
    dist = np.min(abs(cf[:,None]-train),axis=1)
    use = dist <= 400/2048 - 400/16384
    dmin = np.min(abs(cf[use,None]-test))
    assert dmin >= 400/2048 + 400/16384 - 1e-9
    y = a["y"][use]
    noise = a["noise"][:,use]
    assert np.isfinite(y).all() and np.isfinite(noise).all() and np.min(noise[1])>0
    # Deliberately neutralize fitted spectral weights in the original comparator.
    fake = np.broadcast_to(noise[1,:,None]/48, y.shape)
    subset = {"y":y,"noise":noise,"fit":fake, "delay":a["delay"][use],"f":cf[use]}
    for key in ["dmc","dm","step"]:
        subset[key]=a[key]
    return subset, train, int(good.sum()), float(dmin)


def coarse_design(a):
    f = a["f"]
    delay = (a["delay"]-np.min(a["delay"]))/float(a["step"])
    bins = np.minimum(Q-1,(delay*Q).astype(int))
    z = (a["y"]-a["noise"][0,:,None])/a["noise"][1,:,None]
    smear = 2*float(a["dmc"])*float(a["dm"])*(400/16384)/(f**3*T)
    h = np.fft.rfftfreq(N)*Q
    psf, weight, flux = [], [], []
    for group in np.array_split(np.argsort(smear),4):
        psf.append(np.sinc(h)*np.sinc(h*np.median(smear[group])))
        weight.append(np.bincount(bins[group],minlength=Q)/len(f))
        raw = np.zeros((Q,48))
        np.add.at(raw,bins[group],z[group]/len(f))
        flux.append(raw.T)
    return np.array(psf),np.array(weight),np.array(flux)


def accumulated(psf, weight, flux, bank, fold):
    # Profile correlation and model energy for all trial circular shifts.
    signal = np.fft.rfft(bank,axis=1)[:,None,:]*psf[None,:,:]
    if fold:
        avg = weight / weight.sum(axis=1,keepdims=True)
        signal *= np.fft.rfft(avg,n=N,axis=1).conj()[None,:,:]
        a, b = np.zeros_like(flux),np.zeros_like(weight)
        a[:,:,0], b[:,0] = flux.sum(axis=2),weight.sum(axis=1)
        flux,weight=a,b
    z = np.fft.rfft(flux.reshape(len(flux),N),axis=1)
    w = np.fft.rfft(np.tile(weight,(1,N//Q)),axis=1)
    cross = np.fft.irfft((signal.conj()*z[None,:,:]).sum(axis=1),n=N,axis=1)
    squared = np.fft.rfft(np.fft.irfft(signal,n=N,axis=2)**2,axis=2)
    energy = np.fft.irfft((squared.conj()*w[None,:,:]).sum(axis=1),n=N,axis=1)
    assert np.min(energy)>0
    return cross,energy


def pulse_fit(a):
    data = coarse_design(a)
    out,params = {},{}
    for fold in [False,True]:
        corr,power=accumulated(*data,BANK,fold)
        likelihood=np.maximum(corr,0)**2/power
        for tail in [False, True]:
            rows = np.arange(len(BANK)) if tail else np.arange(0,len(BANK),len(TAIL))
            j = rows[np.argmax(np.max(likelihood[rows],axis=1))]
            name = ("tail_" if tail else "gauss_")+("fold" if fold else "phase")
            out[name] = BANK[j]
            params[name+"_sigma"] = float(SIGMA[j//len(TAIL)])
            params[name+"_decay"] = float(TAIL[j%len(TAIL)])
    return out,params


def simple(p):
    # Best Gaussian approximation to a forecast, with no reference data.
    grid = np.stack([gaussian(sig) for sig in np.geomspace(.04,4,64)])
    g = np.fft.rfft(grid-grid.mean(axis=1,keepdims=True),axis=1)
    q = np.fft.rfft(p-p.mean())
    corr = np.max(np.fft.irfft(g.conj()*q,n=N,axis=1),axis=1)
    energy = np.sum((grid-grid.mean(axis=1,keepdims=True))**2,axis=1)
    return grid[np.argmax(corr/np.sqrt(energy))]


def controls():
    # Directly compare FFT and explicit summation over k, phase, frequency group.
    rng=np.random.default_rng(540)
    weights=rng.uniform(size=(4,Q))
    weights/=weights.sum()
    z=rng.normal(size=(4,N//Q,Q))
    flux=weights[:,None,:]*z
    h=np.fft.rfftfreq(N)
    psf=np.stack([np.sinc(Q*h)*np.sinc(h*i) for i in [3,5,8,17]])
    stack=BANK[::41]
    for fold in [False,True]:
        cross,energy=accumulated(psf,weights,flux,stack,fold)
        for k in range(len(stack)):
            for lag in (0,7,128,363,721):
                dot=norm=0
                for j in range(len(weights)):
                    waveform=np.fft.irfft(np.fft.rfft(stack[k])*psf[j],n=N)
                    a=np.roll(waveform,lag).reshape(N//Q,Q)
                    if fold:
                        a=np.broadcast_to((a@weights[j]/weights[j].sum())[:,None],a.shape)
                    norm+=np.sum(weights[j][None,:]*a**2)
                    dot+=np.sum(flux[j]*a)
                assert abs(cross[k,lag]-dot)<1e-10 and abs(energy[k,lag]-norm)<1e-10
    print("Both pulse bank correlations and energies matched direct sums.")


def burst(root,name):
    ap,bp,pp=inputs(root,name)
    a=from_file(ap,["y","f","noise","dmc","dm","delay","step"])
    b=from_file(bp,["t","dt","dm","f","power"])
    initial=from_file(pp,METHODS)
    initial.update({"fixed_025":gaussian(.25),"fixed_050":gaussian(.50)})
    for key in ("timed","blind","catalog"):
        initial[key+"_width"]=simple(initial[key])
    halves,info=register(a,b,"interleaved")
    records,diagnostics=[],[]
    for side in [0,1]:
        models=dict(initial)
        subset,centers,used,separation=matched_channels(a,b,side)
        assert used==info["kept"]
        extra,_=compare_coarse(subset,centers)
        shapes,est=pulse_fit(subset)
        models.update(extra)
        models.update(shapes)
        diagnostics.append(dict(name=name,side=side,ncoarse=len(subset["f"]),nhightrain=len(centers),
                                min_center_separation_MHz=separation,**est))
        left,center,width=window(halves[side])
        Y,Z=spectrum(halves[[side,1-side],left:left+N])
        X=spectrum(np.stack(list(models.values())))
        keep=np.arange(1,K+1)<=24
        low,shift=fit(X*keep,Y*keep)
        # Reconstruct the full wave with the low-frequency amplitude and phase.
        scaled=X*np.exp(-2j*np.pi*shift[:,None]*np.arange(1,K+1)/N)
        gain=(scaled.conj()*low).real.sum(axis=1)/np.maximum(energies(scaled*keep),1e-24)
        fitted=scaled*gain[:,None]
        assert np.allclose(fitted*keep,low)
        for i,k in enumerate(models):
            q=dict(name=name,train=side,method=k)
            for band,ii in BANDS.items():
                q[band]=float((energies(Z[ii])-energies(Z[ii]-fitted[i,ii]))/energies(Z))
            records.append(q)
    return records,diagnostics


def main():
    if not __debug__:
        raise SystemExit("Assertions required")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    controls()
    rows,details=[],[]
    for name in NAMES:
        a,b=burst(args.source,name)
        rows+=a
        details+=b
    write(args.out,"splits.csv",rows)
    write(args.out,"diagnostics.csv",details)
    summary,case=[],[]
    methods=list(dict.fromkeys(r["method"] for r in rows))
    for name in NAMES:
        for m in methods:
            a=[r for r in rows if r["name"]==name and r["method"]==m]
            assert len(a)==2
            case.append(dict(name=name,method=m,**{k:float(np.mean([r[k] for r in a])) for k in BANDS}))
    write(args.out,"cases.csv",case)
    print("high-band mean, median, positive, timed wins against it")
    for band in BANDS:
        table={m: np.array([r[band] for r in case if r["method"]==m]) for m in methods}
        for m in methods:
            vals=stats(table[m])
            delta=stats(table["timed"]-table[m])
            summary.append(dict(band=band,method=m,**vals,**{"timed_minus_"+k:v for k,v in delta.items()}))
            if band=="high":
                print(m,round(vals["mean"],5),round(vals["median"],5),vals["positive"],delta["positive"])
    write(args.out,"summary.csv",summary)


if __name__=="__main__":
    main()
