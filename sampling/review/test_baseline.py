"""Check the self-contained pulse comparator against the original all-input runs."""
from check import NAMES, from_file, inputs, argparse, Path, np, spectrum, fit, energies
from pulse_baseline import predict
from followup import BANK, SIGMA, TAIL
import csv


def run(root, folder):
    with (folder/"parity_selection.csv").open() as fp:
        rows = {r["name"]:r for r in csv.DictReader(fp)}
    count = 0
    for case in NAMES:
        a,b,_=inputs(root,case)
        z=from_file(a,["y","f","dm","dmc","noise","delay","step"])
        f=from_file(b,["f"])["f"]
        output,selected=predict(z,f)
        for name,model in output.items():
            w,t=[float(rows[case][name+"_"+k]) for k in ("sigma","decay")]
            assert w==selected[name]["sigma_ticks"] and t==selected[name]["decay_ticks"]
            original=BANK[np.flatnonzero(SIGMA==w)[0]*len(TAIL)+np.flatnonzero(TAIL==t)[0]]
            fitted,_=fit(spectrum(model)[None,:],spectrum(original))
            assert np.max(np.abs(fitted[0]-spectrum(original)))<1e-10
            count+=1
    print(count,"pulse selections, widths and shapes match, up to cyclic alignment.")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument("source",type=Path)
    c.add_argument("followup",type=Path)
    a=c.parse_args()
    run(a.source,a.followup)
