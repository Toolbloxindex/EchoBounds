# Intensity audit before examining the time series

The two acquisition files have the same size in samples and metadata indicate time steps close to 0.98304 ms. Both come from the public CHIME/FRB Catalog 2 release. Event selection, the quoted flux ratios, delays and passbands were fixed before retrieving the data. The event metadata contain fitted pulse times and widths. The analysis below uses no fitted intensities.

## Primary screen

Use the 162 recorded samples, zero based, in each file. Retain the intersection of quality channels, valid throughout and finite channels in the published band. Use the same nonnegative weights at all times. Begin with a simple unweighted frequency average. Use the 42 samples in [60,102) as the central crop. Average the first and last 56 recorded time samples to estimate the local background. Check drift in those two means. Keep the four-bin gap on either side of the crop out of the noise estimate. Use the sample standard deviation of the 112 time bins. For a contrast w include the fitted-mean variance factor

    sqrt(sum(w*w) + sum(w)**2 / 112).

That scaling assumes independent stationary equal-variance time bins. Diagnose serial correlation, signal self-noise, uncertainty in estimating the variance, and calibration and selection effects before drawing any inference. No family-wise p-value is implied by a signal-to-noise ratio. Treat every shifted off-pulse control as dependent.

Split the instrument channels by parity of the 64-channel group index, and separately by parity of the 256-channel group index. Keep channel positions on the physical instrument, before masking. For each of these two fixed splits, design a signed contrast on the even part alone, then evaluate on the odd part alone. Reverse the direction as a sensitivity check. Also split by the midpoint of the reported frequency band to show spectral localization. The two interleaved splits reuse data. Do not count them as independent bursts.

Select among the following directions on the design channels only. Use the integer-checked projection residual from the background-centered profile. Also consider projecting after adding 0.5 or 1.0 of the design noise standard deviation to every bin, to reduce the number of unhelpful negative weights selected by noise. For the quoted ratio include the explicit rectangular inequalities on intervals of 1 through 6 bins. Test each draft's sign exactly. Exclude directions with no positive entry to avoid presenting a pure background deficit as an echo mismatch. Use the strongest standardized training score. Recompute the signed score, including the fitted-mean term, on the holdout. Save every selected coefficient. No fitted noise adjustment on the test data.

The campaign's four-standard-error mark needs the same burst, the point delay and ratio and a positive score of at least four in the even-to-odd direction on *both* interleaved splits. Inspect all other results for fragility. Preserve low-band and high-band failures. Record point, ±10% flux-ratio envelope, ±0.5 ms delay envelope and both widenings, as well as neighboring integer delays. The envelope uses the paper's brighter-to-fainter ratio with ±10% on that number before inversion.

## Additional descriptive checks

Show a full-band average, a simple two-window difference using two or three samples on each side of the published peaks, pulse timing, broad spectral sub-bands, and empirical off-window comparisons. Classify them as descriptive. They cannot change the gate. If the screen is weak, test power using separate simulations with known truths before committing more resources. Simulations must be kept distinct from inferences on these two already selected events.
