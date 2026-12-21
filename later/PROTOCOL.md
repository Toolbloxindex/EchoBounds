# Which slow records merit a faster look?

The earlier clock trial found reproducible timing information on average. It also exposed large variation between bursts and no robust advantage for neural inference over conventional methods. A user of an intensity archive has a more specific problem. Which bursts should be examined first when a faster measurement is possible?

## Inputs and sequence

Use **all 32 remaining one-offs** assigned by the established [identity table](../trial/identity.json), from FRB20190614C through FRB20190701D. None of the 13 linked repeaters are eligible. No substitution, inspection or transfer of the earlier waveform targets into this test. Each observation supplies one unit. All measurements come from the same receiver and a time span of less than three weeks. This is a new time block within one archive.

The [protocol of the initial clock study](../trial/PROTOCOL.md) governs physical timing, channel validity, pulse windows and erosion of shared spectral coverage. The following three stages separate ranking from high-rate coverage and then from target values.

1. Read the [Catalog 2](https://doi.org/10.11570/25.0066) intensity products and apply the existing 48-tick crop. Compute every priority score, including rivals, using all available intensity channels. Save and hash all 32 records before making **any** request to the beamformed files.
2. Use the exact byte ranges needed by the HDF5 client to read the shape, frequency and clock inventory from the [2024 baseband archive](https://doi.org/10.11570/23.0029). Check for intersection with the power extent. Run the existing fixed 29 predictors including the original seed 372159, as well as the direct alias calculation on nominal coverage. Save and hash all predictions before fetching power.
3. Read the prespecified power strip of at most 144 MB per case. Average in groups of twelve frames, screen channels, register with the hardware clock and apply the same primary conditions as in the earlier trial. Save receipts and compare offline. No prediction can drive the choice of a time lag or the inclusion of another burst.

Log network charges up to 6.8 GB including retries. Pause on technical failures or a disk margin below the local guard. Missing files and prespecified data failures receive no replacement. Unexpected errors halt for review.

## Fixed scores

The measured outcome is observed high-frequency agreement, not a component label or a probability of new structure. The priority uses the 19-coefficient upper response projection in [sideband.py](../sampling/sideband.py). Within each channel sum the nonnegative fitted intensity over time and divide by off-pulse standard deviation. Divide those weights by their root mean square across channels. Scale the normalized observed signals by the weights, perform the same grouped lower-alias elimination and take the squared norm of the resulting complex vector. Larger means higher priority. This feature was selected among earlier experiments. Its absolute scale need not be comparable across instruments.

The fixed comparators are in [rivals.py](../triage/rivals.py) and [feature.py](../triage/feature.py). They include phase-aware energy without spectral weighting, coarse boxcar signal strength, the direct fitted high-frequency fraction, the trained network's high-frequency fraction, signal-strength products with those two estimates, total fitted intensity energy, projection of the fitted signal alone, agreement with it, projection onto its direction, and a response-adjusted proxy. Reversed and permuted phases are reported as negative controls. Neither ranking nor any comparator uses the high-rate archive for features.

For the outcome, use the unweighted projected vector for one side of the guarded frequency split. Compare it with the upper Fourier vector of the measured 30.72 µs trace on the opposite side. Compute the real part of their normalized inner product. Average the two directions within one event. The priority shares coarse observations with this metric. That can influence association. The opposite-side recording does not enter the ranking.

## Decision

Require at least 20 eligible events with valid two-way comparisons, full-band signal-to-noise at least eight and at least 90% whole-window coverage for the alias test in both directions. Otherwise the conclusion is inconclusive. Keep the highest floor(n/3) scores. Ties follow the allocated chronological order. Repeat the ranking in each of 20,000 paired event resamples with seed 349924. Use 2.5% and 97.5% percentile limits. The primary method must meet all of the following.

* Spearman rank correlation at least 0.50 with the measured outcome and a margin of at least 0.05 over the largest correlation among the twelve fixed competitors.
* Mean agreement at least 0.35 in the top third and a gap of at least 0.15 over the rest. The resampled lower limit for that gap must exceed zero.
* In the top third, true alignment beats shuffled agreement by at least 0.15. The disjoint learned waveform loss and spectral skill both improve in aggregate over the identical network without within-tick timing.

A miss stops the primary recommendation. A pass establishes a technical prioritization result only on this sample. A separate statistical superiority statement also requires a positive lower bound for the correlation edge over the strongest competitor, chosen again in each paired bootstrap. A wide interval must be disclosed even if the decision passes.

Report two secondary challenges. Include weak signals that would otherwise qualify. Also rank **before** knowing eligibility, score unavailable targets as zero benefit and report actual eligibility and yield for the top third of all successfully ranked records. Recompute the earlier timing and learned-model gates as transport diagnostics. None may change the new primary decision. Neither estimated ranking nor the baseline comparisons constitute evidence for an individual new source, a unique underlying waveform or intrinsic emission timescales.
