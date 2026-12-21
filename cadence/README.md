# Can an intensity sample resolve a gravitational echo?

Take two delayed copies of one isolated pulse. A photometer integrates the intensity in bins of length T. Adjacent bright bins need not show a dip. Requiring two peaks with an intervening trough creates a delay threshold even for a burst far narrower than a bin.

We recalculated a specific [published search, equations 13–16 and figure 5](https://arxiv.org/abs/2605.19653v2) using its [released tables at a fixed revision](https://github.com/Huan-Zhou-spec/Microlensing-FRBs/tree/0d16865d3a891c1434dd5db8a6c2300077a894e4). CHIME's intensity sampling period is 0.98304 ms for this calculation. The high-mass normalization reproduces. The broad, prespecified sensitivity claim **failed**. At 100 solar masses the phase ceiling removes 13.87% of the nominal exposure, below the required 25%.

## A necessary condition

Let each isolated image have a nonnegative unimodal profile. Include the same instrumental averaging in each response. Put the two image peaks a time d apart and scale the delayed copy by any positive intensity ratio. Ignore noise and interference. Draw one uniform sampling phase relative to the pair.

For one image the difference between samples one period apart can switch only once from positive to negative. On intervals spanning the mode, its later value is nonincreasing while its earlier value is nondecreasing. To see *two* resolved maxima, the compound signal must first decrease and then increase. Both of these strict steps must start between the two single-image sign transitions, which are d apart. Otherwise the two contributions have the same sign. The sampling grid must put at least two step starts into that interval.

The fraction of possible phases meeting that necessary condition is

\[
 \eta(d,T)=\min(1,\max(0,d/T-1)).
\]

The ceiling is sharp for ideal narrow pulses falling into nonadjacent bins. Two spikes landing in consecutive bins fail the dip test regardless of their heights. For a finite pulse, peaks can merge even with a longer delay. A further necessary condition for an equal-width, continuous Gaussian model is given in the [independent derivation](review/REPORT.md). Earlier [work on resolvable lensing delays](https://doi.org/10.1103/PhysRevD.105.103528) also distinguishes intrinsic and instrumental scales.

## The size of the effect

We retain the published width rule, redshift convention, magnification ratio cut and optical-depth weight. Inside that integral multiply by the phase ceiling for each lens redshift and impact parameter. The Gaussian column below also requires the extra Gaussian separation condition. It makes a stronger shape assumption. Fitted intrinsic width can be a poor description of the full observed profile.

| Lens mass, solar | Original exposure | At most, phase | At most, phase and Gaussian | Phase on nonrepeaters alone |
|---:|---:|---:|---:|---:|
| 30 | 14.57460 | 35.30% | 22.05% | 35.37% |
| 100 | 20.66751 | 86.13% | 71.22% | 86.10% |
| 300 | 23.27741 | 98.20% | 90.14% | 98.19% |
| 1,000 | 24.08933 | 99.83% | 97.98% | 99.83% |
| 10,000 | 24.22236 | 99.998% | 99.972% | 99.998% |

One additional sensitivity from a separate implementation places the ceiling at 0.18954 of 6.30033 expected events at 10 solar masses and unit abundance. The primary at 100 solar masses was fixed before data analysis. Selecting only this lower mass afterward would substantially exaggerate the broad result.

The input tables contain 3,641 distinct first records. Following the reference convention leaves 3,564 with usable signal-to-noise ratios. Of these, 112 have zero exposure under the threshold and 2,464 have fitted widths below a bin. The maximum relative difference over all 50 published tabulation points was 0.00080% after matching the tabulated 95% counting prescription. A one-count illustration and a zero-count 95% endpoint differ by almost a factor of three. They answer different questions.

These are ceilings for the stated noiseless channel. Complex intrinsic bursts, imperfect alignment across frequencies, selection, scattering, an incomplete recording, channel masking and chance noise peaks can break the model. A method using phase across channels can also use information discarded here. The table cannot give the survey's actual search efficiency or a revised confidence limit on dark matter.

## Reproduce from the project root

Use Python with NumPy, SciPy and requests. The downloader checks the file size and Git object digest. The reference programs are read as plain text only. About 17.5 MB are transferred.

~~~sh
python -B cadence/acquire.py
python -B cadence/exposure.py --check
python -B cadence/test_exposure.py
python -B -I cadence/review/replay.py cache/cadence
python -B -I cadence/review/replay.py cache/cadence --masses 10 300 --orders 12 24
python -B -I cadence/review/peaks.py
~~~

See [the inputs](inputs.json), [all quadrature results](rates.json), and [independent replay](review/REPORT.md). The two calculations use different integration variables. Both reproduce the strong low-mass suppression and weak high-mass effect. Synthetic checks cover 132,096 impulse phases, 131,072 integrated Gaussian cases, Gaussian mode mergers, direct quadrature and an intrinsic multi-peak counterexample.
