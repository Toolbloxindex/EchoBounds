# Can residual channel timing predict finer burst structure?

**A promising signal, with a serious simple competitor.** On eight designated development bursts the supplied timed forecast had positive skill above coarse Nyquist in six. It beat blind on five, below the six wins specified in [PLAN.md](PLAN.md). A single Gaussian pulse with one exponential tail, fitted exclusively to the matched coarse channels and their residual times, almost tied timed on average and beat it on five. These data do not establish an advantage of learning over fitting a pulse model.

I knew the director's development screen was favorable and knew the named primary and control methods. Before fixing the test I examined array keys, shapes, timing, frequency and coarse fit statistics. After the plan I inspected high-rate support and forecast ranges, then froze the primary code before scoring. No other results, code or labels were consulted. [The stronger pulse and noise controls](FOLLOWUP.md) are exploratory follow-ups to the initial results.

## What was scored

Each figure below is the reduction in held-channel squared error in frequencies **above 0.5 through 2 cycles per 0.98304 ms coarse tick**, divided by the held channel group's total energy over positive frequencies through 2 cycles per tick, with DC excluded. A score of zero corresponds to predicting no high-band content. A score of 0.09 represents an improvement equal to 9% of the scored total energy. It is not a fraction of true fine structure recovered. Negative values mean the attempted detail hurt.

| Case | Timed | Blind | Catalog | Pulse with phases | Pulse after pooling |
|---|---:|---:|---:|---:|---:|
| FRB20181231C | .0164 | .0205 | .0116 | .0086 | .0086 |
| FRB20190102A | −.0082 | −.0068 | −.0907 | −.0038 | −.0015 |
| FRB20190106B | .0728 | .0271 | .0392 | .0735 | .0453 |
| FRB20181221A | −.0067 | .0016 | −.0161 | .0001 | .0001 |
| FRB20190110A | .0781 | .0511 | .1169 | .0665 | .0483 |
| FRB20181221B | .0663 | .0576 | .0175 | .0327 | .0327 |
| FRB20181220A | .1754 | .1185 | .0844 | .1943 | .1504 |
| FRB20181209A | .3157 | .1603 | .3185 | .3310 | .2088 |
| **Mean** | **.08872** | **.05373** | **.06017** | **.08785** | **.06158** |

The median paired timed gains against blind and catalog were .01780 and .02151, with positive means after dropping any one case. Against the phase-aware pulse, the median paired difference was −.00257 and dropping one case could reverse the mean. Retaining phases improved the pulse fit in four cases, hurt it in one and tied in three. The pooled control keeps the phase distribution in each dispersion group while removing its link to individual channel amplitudes.

## Registration, noise and controls

For each high-rate row subtract the cold-plasma delay \(K\,\mathrm{DM}/f^2\) from its frame times using the supplied coherent DM and the coarse dispersion coefficient. Remove the row median, divide by the median absolute first difference scaled for independent Gaussian noise, interpolate to common 30.72 μs frames and average pairs. Three rows in total were excluded for extreme time coverage. Interleaved frequency rows form two groups. Find the strongest boxcar response at 4, 16 or 64 fine samples on one group and extract 768 samples centered there, clipped at the support boundaries. The two groups' trigger centers always agreed within one 61.44 μs sample. See [the baseband data description](https://pure.uva.nl/ws/files/226910707/Updating_the_First_CHIME_FRB_Catalog_of_Fast_Radio_Bursts_with_Baseband_Data.pdf#page=9) for the instrumental context. The supplied power products are already coarser than native baseband voltages.

For each method independently choose a cyclic shift on a quarter-fine-sample grid and one nonnegative gain against the training group. Keep both fixed on the other group, swap and average. The primary fit uses the whole scored band. Mean full-band scores were .84850 timed, .80844 blind, .81278 catalog and .84500 phase-aware pulse. For the uppermost one-to-two cycle band the scramble control alone slightly exceeded timed (.0226 versus .0203). The fitted shift and gain can make generic narrow peaks look effective. In FRB20181209A even the forecast named noise scored .3181 over the primary high band.

The [cross-power diagnostics](run/checks.csv) compare the two high-rate groups. The normalized high-band correlations in the two negative timed cases were −.047 and .102. There was little consistent fine signal to recover there. Coarse and high-rate observations of the same event can share noise. Changing the DM to the coarse value gave mean timed skill .0891. Using an alternative dispersion coefficient of 4148.808 gave .0683, and a contiguous low/high split gave .0714. Evolution with frequency can penalize the last comparison.

**Exploratory registration limited to the training group's low frequencies** left the high band out of lag and gain fitting. The trigger still came from the training wave. Timed averaged .08075, blind .04424, catalog .04833 and scramble −.03783. The phase-aware pulse averaged .07630 with four paired timed wins and median timed difference −.00109. A Gaussian approximation to timed using only its inferred width scored .04141. The timed result extends beyond a single Gaussian width, but the exponential-tail competitor remains close.

**Nonoverlapping input check.** I refitted the simple pulse for each direction using only coarse channels inside the high-rate training frequencies with an edge guard, discarding fitted spectral weights. The nearest retained coarse center was at least .23193 MHz from any held high-rate center, whose half-band is .19531 MHz. With low-band registration the phase-aware and pooled pulses scored .06525 and .06218. The paired median difference was zero, with three wins, three ties and two losses. Less bandwidth and SNR can shrink the effect. The supplied timed forecasts could not be refitted on these exact subsets and should not be treated as independent of the evaluation channels. Shared DM, band selection and preprocessing remain even for the new controls.

## Portable comparator and replay

[The NumPy-only pulse comparator](pulse_baseline.py) calls `predict(coarse, centers_MHz)`. It requires only the coarse arrays and a list of band centers. It tests 18 Gaussian widths from 0.05 to 4 ticks with seven choices of causal decay including zero. Four frequency groups approximate intrachannel dispersion smearing. The forward model includes a rectangular coarse integration and 16 bins of fractional delay. FFT correlations evaluate all circular shifts and positive gains using only coarse data. Returned shapes have unit peak centered at sample 384. The high-rate data do not select a width, decay or pulse family. [The direct comparison](portable.log) confirmed all 32 shapes and parameter selections up to alignment. This is a fixed shape library and approximate instrument response, without an assertion of physical scattering measurements.

Run Python 3.10+ and NumPy in this directory with DATA pointing to the root containing the eight coarse files and the power and predictions subdirectories.

```text
python -B test_check.py
python -B check.py DATA run
python -B followup.py DATA followup
python -B parity.py DATA followup
python -B test_baseline.py DATA followup
```

[Input hashes](run/inputs.csv) · [Primary case scores](run/scores.csv) · [Primary summary](run/summary.csv) · [Low-frequency registration and disjoint controls](followup/cases.csv) · [Equal-input cases](followup/parity.csv) · [Equal-input summary](followup/parity_summary.csv).

The eight bursts are development cases. Above-Nyquist spectral power can come from an ordinary narrow pulse. It does not show two resolved components, validate absolute arrival times, establish a new instrumental sampling interval or measure a lensing detection rate. The informative next test would freeze the pulse competitor and evaluate both models on new bursts with nonoverlapping channel inputs and low-band registration.
