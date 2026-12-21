# Can sub-bin timing predict a separate power recording?

## Decision

This is a test of a method selected on eight earlier, comparatively bright development observations. It has two distinct claims.

1. Does a simulation-trained estimator improve pulse reconstruction over both timing-blind and timing-aware conventional methods?
2. Do residual channel times convey useful information above the sampling Nyquist frequency when the output channels are withheld?

The first can fail even if the second succeeds. Neither implies the original number of peaks, a new astrophysical source or physical fidelity down to a nominal output-pixel width. The earlier component-counting claim failed.

## Allocation

The [2024 beamformed release](https://doi.org/10.11570/23.0029) lists 140 names. The first 35 through FRB20190124F were available in development. Join only the remaining names to event identifiers and repeater links in [CHIME Catalog 2](https://doi.org/10.11570/25.0066). Exclude all 13 with a reported repeater association from this comparison, including links to a development source. The next 60 chronological records among the remaining 92 are the test, from FRB20190130B through FRB20190614A inclusive. Retain the last 32 as a separate reserve. One event is one unit. No substitutions or later event inspection. The sources are designated one-off by this version of the catalog, and may not all be physically independent.

Only filenames, identity fields and the allocation are used in advance. The public web catalog includes descriptions of some bursts. No time series, morphological labels or outcomes from this new cohort were used to choose the methods. The physical recordings share instruments and the same underlying emission.

## Procedure

Reproduce the 48-tick intensity crop, signal flags and off-window normalization from development. Require the 0.98304 ms grid, eligible baseline and finite fit. Fetch the frequency and start-frame metadata of the beamformed release. The capped high-rate interval contains at most 144,000,000 bytes of contiguous measured power per event. Its location uses only the full-band coarse fitted fluence, with no beamformed signal. Use all available frequencies if the interval is shorter. Require 16 nominal high-rate channels.

Estimate the waveform using the entire **nominal** interval, without seeing the time or frequency quality of high-rate power. Use 16 evenly spaced residual-time groups. Require at least 128 relevant coarse channels and two channels per phase group. Keep the 372159 seed and original weights. Do not select among training repetitions. Compute all 29 curves, including both direct fitted normalizations and the equal mixture of the fine catalog profile with the empirically fitted single pulse. These have the same frequency coverage and the same hardware clock convention. Hash the entire prediction table for every event before requesting any high-rate signal. Data unavailability is recorded. Transient errors pause acquisition, with a resumable request. Never change the allocation or timing algorithm to rescue a score.

Process the paired high-rate stream at 30.72 µs, with at least nine of twelve original frames per polarization. Use the fixed robust channel screen from development. Require at least ten surviving channels. The hardware frame counter, a 2.56 µs frame duration, the **coarse** dispersion measure, the matched reference frequency and each channel's timestamp determine the placement of every sample. The fine arrival times are never fitted to a prediction. Only a single nonnegative amplitude may be fitted. Software masking and relative clock accuracy can limit alignment.

The full interval must have a strongest boxcar signal-to-noise ratio at least eight with center inside the central 32 coarse ticks. The score window is fixed at those 32 ticks. At least half the usable high-rate channels must be present at a scored sample and at least 75% of the window must have coverage. Also compute two disjoint comparisons, training the prediction on high-rate channel IDs modulo eight in {0, 1, 2} and assessing against {4, 5, 6}, then swapping the sides. One guard channel is left at each boundary. The algorithm takes **only the corresponding coarse channels** plus common timing and fit metadata as input. Each side requires ten beamformed channels and 75% time coverage. There is no separate signal threshold by side. Average the two directions within one event.

Frequency groups can share the fitted dispersion measure, the published intensity parameters, environmental noise and the same instrument. The direct catalog method has the information advantage of a full-band fit. The guard blocks and explicit timing test reduce confounding. They cannot establish independence in every respect.

## Measured waveform

For the common grid, smooth both traces with a Gaussian of standard deviation 0.10 ms, skipping unavailable samples in the reference. For reference vector v and prediction p report

\[
 L=1-\frac{\max(0,p^T v)^2}{\|p\|^2\,\|v\|^2}.
\]

A zero prediction has unit loss. Use equal event weights. Report 0.05 and 0.20 ms smoothings separately. For inference on relative loss choose one comparator per family with the lowest average loss, favoring the competitors. Reselect the best mean within each event bootstrap. The [method lists](common.py) exclude randomized, scrambled and hybrid neural controls from the conventional family.

For spectral skill, fit one amplitude on frequencies strictly above zero and at or below 0.5 cycles per tick. Evaluate reduction in squared error at frequencies above 0.5 through 2, divided by total reference energy from positive frequencies through 2. Report separate contributions below and above 1. The test uses no fitted high-frequency phase or temporal shift. Linearly interpolate gaps identically in both traces for this transform only.

## A check requiring no neural prior

Fractional arrival offsets can make two aliased harmonics distinguishable. Use 48 ticks, positive frequencies F = k/48 with k = 25 through 43, and their lower aliases u = F − 1. Let d be the measured residual arrival offset in ticks for a frequency channel. Let H be a product of the bin-averaging and intrachannel dispersion responses, each a normalized sinc. After transforming the recorded signal at u and removing the known lower-band phase, the idealized two-harmonic equation for that channel is

\[
 Z = H(u) S(u) + H(F) e^{2\pi i d} S(F) + E.
\]

Other harmonics, frequency evolution and noise enter E. Within each 12.5 MHz interval allow the lower component to have arbitrary complex level and slope as a function of frequency. Orthogonally remove those two nuisance columns from the upper response vector. Form the complex correlation of the remaining column with Z and divide by its Euclidean norm. This annihilates the lower contribution exactly under the stated local model, even if it is much stronger. It is not a universal separation theorem for arbitrary chromatic emission. Code and a 500-fold synthetic interference control are in [sideband.py](../sampling/sideband.py).

Compare this 19-coefficient vector to the same Fourier coefficients of the clock-registered high-rate signal from the disjoint frequency channels. Use the real inner product divided by both norms. Weight all events equally. Average both directions. Require 90% coverage of the full 48-tick interval in both directions. Controls permute d within each interval using a fixed seed, change its sign, or move the recovered waveform by eight ticks. Report the residual after subtracting the published fit separately. It cannot change the decision.

## Boundaries fixed in advance

Use 20,000 paired event bootstraps and percentile limits at 2.5% and 97.5%. The lower end is a one-sided 97.5% check for each of the two claims. Each claim requires **all** its conditions. These are decision thresholds on this catalog, with no survey-wide confidence guarantee. No presumed independence of frequencies, pulse components or folds. Report wins, leave-one-event sensitivity and every failure. A tie is never a win.

- At least 30 full cases are needed to judge either claim.
- **Learned advantage** requires 15% lower average loss than the best timing-blind method, 5% lower than the best timing-aware conventional method, and strictly positive lower bootstrap limits for both. The first network must win at least 60% of the events against the first comparator and at least 50% against the second.
- **Useful timing information** needs at least 24 eligible disjoint comparisons, including at least 24 complete alias comparisons. Relative loss must improve at least 10% against the same network with the phase groups averaged, with a positive lower limit and at least 55% wins. The disjoint above-Nyquist skill must be positive and improve by at least 0.005 over that blind control with a positive lower limit. Direct alias agreement must average at least 0.07, have positive median, exceed both reversal and displacement, and beat the shuffled mean by at least 0.05 with a positive paired lower limit.
- Failure to reach the necessary case count is inconclusive. A miss with sufficient cases stops that claim. A timing result on its own supports a measurement tool with the stronger conventional controls available alongside the network. It cannot support claiming that learning is necessary.

## Replay

After the lock, run these from the project root. The first operation checks the source, weight and allocation digests. Network fetches are bounded by 13 GB including retries. Leave more than 6 GB free. The local store resumes by receipt. Run only one retriever at a time. The final two commands for verification require no network.

~~~sh
python -B trial/run.py integrity
python -B trial/run.py forecast
python -B trial/run.py measure
python -B trial/run.py check
python -B trial/checks.py
~~~

The last command also requires the original eight development inputs and parameters. The original run uses the record subcommand once before the check. Existing files are never silently replaced. Runtime receipts include wall times and can differ on replay. Rebuilding numerical results bit for bit can require the reference environment. The high- and low-rate measurement arrays are excluded from the repository.
