"""Exploratory equal-input check. The same simple pulse uses all matched channels."""
from check import (np, argparse, Path, NAMES, inputs, from_file, join, spectrum, fit, score,
                   register, window, energies, BANDS, stats, write, N, K)
from followup import pulse_fit


def main():
    if not __debug__:
        raise SystemExit("Assertions required")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    records,diagnostics=[],[]
    for name in NAMES:
        ap,bp,pp=inputs(args.source,name)
        a=from_file(ap,["y","f","noise","dmc","dm","delay","step"])
        b=from_file(bp,["t","dt","dm","f","power"])
        pred=from_file(pp,["timed","blind","catalog","scramble"])
        use=join(a["f"],b["f"])
        assert np.all(np.isfinite(a["y"][use])) and np.min(a["noise"][1,use])>0
        coarse=dict(a)
        for k in ("y","f","delay"):
            coarse[k]=a[k][use]
        coarse["noise"]=a["noise"][:,use]
        pulses,params=pulse_fit(coarse)
        pred.update(pulses)
        diagnostics.append(dict(name=name,nmatched=int(use.sum()),**params))
        ordinary,info=score(name,a,b,pred,"interleaved")
        halves,_=register(a,b,"interleaved")
        xp=spectrum(np.stack(list(pred.values())))
        keep=np.arange(1,K+1)<=24
        out=[]
        for side in [0,1]:
            left,_,_=window(halves[side])
            y,z=spectrum(halves[[side,1-side],left:left+N])
            fit_low,lag=fit(xp*keep,y*keep)
            shape=xp*np.exp(-2j*np.pi*lag[:,None]*np.arange(1,K+1)/N)
            alpha=np.sqrt(energies(fit_low)/np.maximum(energies(xp*keep),1e-24))
            model=alpha[:,None]*shape
            assert np.allclose(model*keep,fit_low)
            out.append({k:(energies(z[ii])-energies(z[ii]-model[:,ii]))/energies(z)
                        for k,ii in BANDS.items()})
        for i,k in enumerate(pred):
            records.append(dict(name=name,method=k,registration="broad",
                                **{band:ordinary[i][band] for band in BANDS}))
            records.append(dict(name=name,method=k,registration="low",
                                **{band:(out[0][band][i]+out[1][band][i])/2 for band in BANDS}))
    write(args.out,"parity.csv",records)
    write(args.out,"parity_selection.csv",diagnostics)
    summary=[]
    for reg in ["broad","low"]:
        for band in BANDS:
            table={m:np.array([r[band] for r in records if r["method"]==m and r["registration"]==reg])
                   for m in pred}
            for m in pred:
                delta=stats(table["timed"]-table[m])
                vals=stats(table[m])
                summary.append(dict(registration=reg,band=band,method=m,**vals,
                                    **{"timed_minus_"+k:v for k,v in delta.items()}))
                if band=="high":
                    print(reg,m,"mean",round(vals["mean"],5),"median",round(vals["median"],5),
                          "timed wins",delta["positive"],"delta median",round(delta["median"],5))
    write(args.out,"parity_summary.csv",summary)


if __name__=="__main__":
    main()
