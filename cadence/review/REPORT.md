# Can finite intensity sampling resolve the nominal lensing exposure?

**Only 35.30% of the nominal optical depth at 30 solar masses can yield two noiseless separated peaks under the uniform-phase, single-profile assumptions below.** At 100 solar masses the ceiling rises to 86.13%, and at 10,000 it is 99.998%. Cadence alone has little effect on the reported high-mass scale. It can matter substantially at the low-mass end.

This was a targeted independent calculation. The director provided the three masses, cadence, proposed inequality and the count-convention question. I knew no prior numerical results from the director. I read [the paper, version 2, section III](https://arxiv.org/html/2605.19653v2#S3), the two published arrays and inert text of the authors' programs. I accessed no other project results and executed no outside research code.

## Results

The first three rows were specified before calculation. The last two are follow-up checks at the article's quoted scales. Exposures are sums of Eq. 15 at \(f_{\rm PBH}=1\), following Eq. 16. The phase column is an optimistic upper bound on the same integral for the stipulated channel.

| Solar masses | Nominal | Phase ceiling | Fraction | Nominal zero-count 95% | Lowest possible 95% from phase ceiling | Nominal one count |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 14.574602 | 5.145207 | 35.303% | 0.20554 | 0.58224 | 0.06861 |
| 100 | 20.667525 | 17.801163 | 86.131% | 0.14495 | 0.16829 | 0.04839 |
| 10,000 | 24.222361 | 24.221957 | 99.998% | 0.12368 | 0.12368 | 0.04128 |
| 10 | 6.300329 | 0.189542 | 3.008% | 0.47549 | 15.80515 | 0.15872 |
| 300 | 23.277405 | 22.857767 | 98.197% | 0.12870 | 0.13106 | 0.04296 |

If a zero-candidate count has mean \(fE\) under an independent Poisson model, the upper endpoint is \(-\log(0.05)/E\). Replacing true exposure by an upper bound gives a **floor on that endpoint**. At 10 solar masses even dropping the uniform-phase assumption and requiring only a lag above one tick gives exposure 0.63054. No physical \(f\le1\) reaches the paper's three-expected-count criterion there through this channel. A single source contributes 59.6% of the random-phase ceiling at that mass. At 300 solar masses the nominal 12.87% and phase floor of 13.11% are consistent with the paper's approximate 13% scale. There is no basis here to validate or reject either individual candidate.

The authors' [public repository linked in the paper](https://github.com/Huan-Zhou-spec/MICRO-FRB) supplies the conventions. In the archived function text `fpbh_data.py.txt`, `Nlen2=1` makes the log ratio equal one. This yields \(1/E\), consistent with the approximate 4% one-count inset near the high-mass plateau. The commented 95% choice would yield \(2.996572/E\) using that log ratio at \(N=3564\), close to \(2.995732/E\) from Poisson zero counts. The source setting alone cannot identify how a previously generated figure was made.

## Sharp phase bound

Let \(p(t)\) be a continuous profile nondecreasing up to a mode and nonincreasing thereafter. The sampled waveform is \(p(t)+r p(t-d)\), with \(r>0,d\ge0\), on a lattice of spacing \(T\). The profile can absorb identical rectangular integrations. Indeed a sliding box integral of a unimodal function stays unimodal because its derivative is a first difference of the original profile.

The step \(p(t+T)-p(t)\) is nonnegative before some \(c\) and nonpositive after it. Only the interval crossing the mode needs checking, and on it the step is nonincreasing. A strict downstep followed later by a strict upstep of the sum therefore requires **two lattice points inside \((c,c+d)\)**. This is necessary for two strict maxima, and also for distinct flat peaks separated by a dip. With phase uniform modulo \(T\) given the source and lens parameters, the probability of those two points is
\[
  \min(1,\max(0,d/T-1)).
\]
For point samples the triangular pulse \(p(t)=\max(0,1-2|t|/T)\) attains it. Each copy occupies precisely its nearest lattice index for almost every phase, and the two indices must differ by at least two. For rectangular bins, increasingly narrow compact pulses approach it.

This is an envelope over shapes. It is not necessarily attainable under the catalog widths, SNR, burst window or morphology. The search code uses local peak finding and later filters. Noise, intrinsic doublets, differing image profiles, phase-dependent selection and inference from features other than separated peaks fall outside this guarantee. A multi-component emitter gives a simple counterexample to extending it without unimodality. Thus these numbers cannot by themselves replace a survey injection and recovery study.

## Independent calculation

[Catalog 2](https://arxiv.org/html/2601.09399v1) lists sub-burst widths in seconds. I retained 83 first repeaters and 3,481 nonrepeaters with finite positive fitted SNR. Width and excess DM were valid in these rows. There were 112 with SNR at most 10, giving zero cross section. I solved \(DM_{\rm exc}=855z+200/(1+z)\) and floored 411 nonpositive redshifts at 0.001 as in the source. Omitting these instead changes the three nominal exposures by under 0.000018. The [Colossus Planck18 parameters](https://bdiemer.bitbucket.io/colossus/_static/tutorial_cosmology_basics.html) give \(\Omega_m=0.3111\), \(h=0.6766\). I used \(\Omega_{\rm DM}=0.2621\) and a radiation density of \(9.139\times10^{-5}\). The [CHIME fitburst methods](https://iopscience.iop.org/article/10.3847/1538-4357/ad27d6/pdf#page=8) specify \(T=0.98304\) ms for intensity data.

For dimensionless comoving distance \(\chi(z)=\int_0^z dz'/E(z')\), \(E=H/H_0\), the lens weight in flat geometry is
\[
 \tfrac32\Omega_{\rm DM}(1+z_l)\chi_l(1-\chi_l/\chi_s)/E(z_l).
\]
Integrate this against the permitted area in \(d(y^2)\). Write \(d=K H_y\) with \(K=4GM(1+z_l)/c^3\) and \(H_y=y\sqrt{y^2+4}/2+2\,\mathrm{asinh}(y/2)\). The upper impact comes from \(R_{\max}=\mathrm{SNR}/10\), the lower from \(d>w\). Split additionally at \(d=T,2T\). For the partial ramp use
\[
 \int 2y H_y\,dy=
 y(y^2-2)\sqrt{y^2+4}/4+2(y^2+1)\,\mathrm{asinh}(y/2).
\]
Direct quadrature cross-checks this primitive. The nominal and phase totals agree to at least eight decimals after increasing outer quadrature from 12 to 48 nodes per smooth segment. Numerical precision does not quantify astrophysical uncertainty.

## Gaussian sensitivity

Treating fitted intrinsic width as the Gaussian standard deviation is consistent with the [Catalog 2 fit model](https://iopscience.iop.org/article/10.3847/1538-4365/ae3828/pdf#page=10). It is only an illustrative shape assumption for the effective time series. For two continuous equal-width Gaussians of ratio \(R\ge1\), two modes require \(d>2\sigma\cosh v\), where \(\sinh(2v)-2v=\ln R\). This follows by imposing a double stationary point at the merger, with distances to the two centers \(\sigma e^{\pm v}\). Here \(R\) is the actual ratio at \(y\). With \(u=2\,\mathrm{asinh}(y/2)=\ln R/2\), the delay factor is \(u+\sinh u\). Its logarithmic derivative is at least \(1/u\), whereas the threshold's is \(1/\sinh(2v)<1/(2u)\). There is a unique lower cut. Imposing this necessary test **and** the phase ceiling gives exposures 3.213494, 14.719290 and 24.215507 in the original mass order. These remain upper bounds.

For a separate exact point-sampling check set \(T=1\). On the interval between the centers define \(h(x)=e^{-(x-1/2)^2/(2\sigma^2)}-e^{-(x+1/2)^2/(2\sigma^2)}\). The step centered at \(x\) is negative when \(F=\log h(x)-\log h(d-x)+\log R>0\). Its derivative is
\[
 \sigma^2 F'=1-d+1/(e^{x/\sigma^2}-1)+1/(e^{(d-x)/\sigma^2}-1),
\]
strictly convex and symmetric. When \(F\) has three simple roots \(r_1<r_2<r_3\), two peaks require a step center on each side of \(r_2\) inside those roots. The exact phase fraction is \(\max(0,\min(1,r_2-r_1)+\min(1,r_3-r_2)-1)\). Otherwise it is zero up to phase ties. At \(d=1.5,\sigma=0.4,R=2\) the fraction is 0.452815 versus the universal 0.5. A separate integrated-bin grid found zero of 16,384 phases at those settings.

## Replay

Run Python 3.10+ and NumPy from this directory. DATA is the directory of the two published NPY files. Input checksums are embedded, and object deserialization is disabled.

```text
python -B -I replay.py DATA
python -B -I replay.py DATA --masses 10 300 --orders 12 24
python -B -I peaks.py
```

The matching outputs are [replay.log](replay.log), [endpoints.log](endpoints.log) and [peaks.log](peaks.log). No catalog files or third-party programs are redistributed.
