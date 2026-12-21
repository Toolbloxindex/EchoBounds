"""Small independent controls for scoring and phase inversion. Python + NumPy."""
import numpy as np
from check import N,T,K,Q,GRID,spectrum,fit,energies,compare_coarse,score,register


def run():
    x = np.arange(N)
    p = np.exp(-.5*((x-347)/4)**2) + .4*np.exp(-.5*((x-363)/5)**2)
    s = np.fft.rfft(p)
    transfer = np.exp(-2j*np.pi*np.arange(len(s))*49.25/N)
    y = np.fft.irfft(s*transfer*2.7,n=N) + 52
    model, lag = fit(spectrum(p)[None,:],spectrum(y))
    assert lag[0]==49.25
    assert np.max(np.abs(model[0]-spectrum(y)))<1e-10
    print("Subsample lag, scale, DC passed.")

    # Synthetic noiseless data exactly integrated over the single coarse tick.
    f = np.linspace(600,620,64)
    phases = np.tile(np.arange(Q),4)
    h = np.sinc(np.fft.rfftfreq(N)*Q)
    smooth = np.fft.irfft(s*h,n=N)
    target = np.hstack([smooth[q::Q,None] for q in phases]).T
    nominal = {"f":f,"y":target,"fit":target,"step":T,"noise":np.array([np.zeros(64),np.ones(64)]),
               "delay":phases*GRID,"dmc":4149.377593,"dm":0}
    out,info = compare_coarse(nominal,f)
    assert info["phase_buckets"]==16
    quality = {}
    for key,v in out.items():
        test, _ = fit(spectrum(v)[None,:],spectrum(p))
        quality[key] = float(1-energies(test[0]-spectrum(p))/energies(spectrum(p)))
    assert quality["nnls_phase"]>quality["nnls_fold"]
    print("Synthetic phase check",quality)

    # Artificial dispersed pulse, independent coarse and power units.
    dm = 550.
    dt = GRID/2
    t = nominal["dmc"]*dm/f**2
    power = np.zeros((64,3800))
    rng = np.random.default_rng(108)
    for j in range(len(f)):
        power[j,1300:1300+2*N]=np.repeat(p,2)*500
        power[j] += 9+rng.standard_normal(3800)
    b = dict(f=f,power=power,t=t,dt=dt,dm=dm)
    a = dict(dm=dm,dmc=nominal["dmc"])
    m,info=score("synthetic",a,b,{"right":p,"wrong":np.roll(p,21)**.08},"interleaved")
    assert m[0]["all"]>.999 and m[0]["high"]>m[1]["high"]
    assert m[0]["lag_disagreement_ms"]==0 and info["trigger_difference_ms"]==0
    print("Synthetic known dispersed profile passed.")


if __name__=="__main__":
    run()
