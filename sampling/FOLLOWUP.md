# Can we recover the waveform without lining it up by eye?

**There is evidence for useful timing information. The neural advantage is uncertain.** We followed up the [first eight selected events](README.md) in four ways. All results on this page refer to that same development set. None is a fresh sample.

## Use the clock

A dispersed burst sweeps across the radio band. For a channel at frequency f, subtract the propagation delay relative to the reference frequency. An ordinary intensity file stores the residual within each bin. Write the residual as a fraction of a tick after subtracting the midpoint of the channel residual range. The 16 phase groups used by the network thereby acquire exact nominal positions on this time axis.

The high-rate archive also records a hardware counter for the first 2.56 µs frame at each frequency. The [clock calculation](anchored.py) uses these independently recorded counters, the coarse dispersion measure, the same reference frequency, and a common grid of twelve frames. It registers signals before inspecting their heights. We choose no shift or center from the fine signal. One nonnegative amplitude can still vary. We score a fixed interval of 16 coarse bins on either side of the common origin.

## Give the conventional methods a fair test

1. Evaluate the fitted [CHIME parameters](https://arxiv.org/abs/2311.05829) directly at fine times instead of inverting the already averaged catalog trace. Include the frequency-dependent exponential scattering tail and the spectral envelope. [Implementation](strong.py) · [Results with fitted lags](strong.json)
2. Compare to a [simple independent fit](review/REPORT.md). It searches 18 Gaussian widths, seven exponential tails, and all integer shifts on the fine grid. Selection uses only the measured coarse channels. For the clock experiment [retain its fitted shift](pulse_grid.py).
3. Form the normalized average of these two estimates. This costs no extra labels.
4. Predict on channels whose native index modulo 8 is 0, 1 or 2 and score on 4, 5 or 6. Swap and average the two scores within each event. This separation leaves a guard channel on each side. The fitted DM and the catalog parameters can still depend on the complete record. Restricting the input also reduces signal strength.

## What changed

Smaller normalized waveform errors are better. The last two columns measure improvement in normalized spectral error from 0.5 to 2 cycles per coarse tick. There the gain is determined using only lower frequencies, to prevent a free fit to the fine features. Larger is better.

| Estimate | Error, matched | Error, separated | Spectral skill, matched | Spectral skill, separated |
|:--|--:|--:|--:|--:|
| Original network | .06836 | .13388 | .09200 | .06402 |
| Same model without within-bin phase | .10915 | .18354 | .04172 | .01688 |
| Fresh T4 training | .06733 | .13274 | .09511 | .06704 |
| Fresh T4 without phase | .10502 | .17960 | .04906 | .02323 |
| Direct fitted spectrum | .08658 | .12384 | .07159 | .06960 |
| Gaussian and tail | .08901 | .13403 | .07291 | .06307 |
| Average of both conventional estimates | .07539 | .12022 | .08389 | .07342 |
| Network and direct fit | .07134 | .11928 | .08546 | .07325 |

[Full scores](separation.json) · [T4 replay](t4/comparison.json) · [Recorded counter test](unaligned.json)

Under the original protocol with free alignment, the direct fit improved conventional loss from .08849 to .07773. The neural advantage dropped from 26.8% to 16.7%. Only five of eight cases favored the network. A bootstrap interval included a loss. With fixed clocks, a learned advantage remained on matched frequencies, but disappeared against the combination when the bands were separated. A separate [independent analysis](review/REPORT.md) also found realistic simple competitors.

Training a four-band network on 147,456 artificial examples for 146.6 seconds yielded .06865 and .13293. This missed the [prespecified promotion criteria](multiband.plan.lock.json). It remains a diagnostic. In particular, even a larger pulse model may lose on close pairs. [Training](multiband/training.json) · [Cases and controls](multiband/test.json)

The fresh T4 seed used the identical original simulator and 69,120 artificial examples on a different device and library build. Training and checks took 149.18 seconds with pacing. This repeats the qualitative comparison with the same observations. It gives no additional independent cases. [Training receipt](t4/training.json)

## A direct alias test

A second calculation bypasses neural inference. The low-frequency component and the first upper alias occupy the same coarse Fourier bin. They have different phase across channels. The [derivation](../trial/PROTOCOL.md) gives the underlying assumptions. The two signals can be separated if their intensity varies smoothly enough across a small frequency interval.

In the separated-channel test, mean real normalized agreement with independent fine samples was .2195, compared with .0167 after scrambling phases. Seven of the eight agreement scores were positive. After subtracting the fitted waveform, agreement fell to .0728. Variations in spectra, imperfect compensation and shared instrument effects remain possible confounders. [Direct test](sideband.py) · [All results](sideband.json)

## Reproduction

Run the [development downloads and first scoring check](README.md) from the project root first. The first two commands below read the same eight coarse records and the associated clock fields from public storage. The checks use the saved weights, so they do not allocate a remote device.

~~~sh
python -B sampling/parameters.py
python -B sampling/clocks.py --all
python -B sampling/strong.py --check
python -B sampling/anchored.py --check
python -B sampling/separation.py --check
python -B sampling/channel_test.py --check
python -B sampling/reproduce.py --check
python -B sampling/sideband.py
python -B sampling/test_sideband.py
~~~

For the alternative scoring convention run the [separate replay](review/REPORT.md) from its directory with the path to the project's cache/stagger folder. File-level ZIP digests in that separate report relate to the exact original machine. Array contents are checked by the main evaluation. Training from scratch is optional. The model program, numeric configuration, seeds and all available training logs are included.
