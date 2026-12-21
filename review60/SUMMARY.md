# Independent audit of the 60-event CHIME timing trial

**Verdict.** The useful-timing decision reproduces on the eligible subset. The evidence supports mean improvement for these selected observations. The 10% point threshold is fragile. Learned superiority over conventional timing-aware methods fails. A literal guarantee that zero power bytes were requested before the lock fails too. I found no evidence of use of those bytes in the forecasts.

I read the protocol and source definitions, knew the direction of the suspected result and had access to earlier development examples. I wrote independent numerical routines without running the project code. I computed the principal event estimates and inference before inspecting the 60-case score file. Reconciliation subsequently identified a small denominator safeguard and used the original resampling seeds. This audit uses the original trial files. It is neither a fresh observational sample nor a blind prediction exercise.

## Replication

I verified the 60 manifest identifiers and forecast ledger SHA-256 `c49629157abc807c7329962fa8be60a0f7d3b8c75c659159f3fde8cbf9060563`, linkage to the archived receipts, field-byte hashes, logged ordering, nominal strip choice and requested ranges. The recorded timestamps establish internal consistency only. The 59 reduced observations had complete coverage in every split. FRB20190214C was recorded as having insufficient valid beam support. Five full-band boxcars missed SNR 8, namely FRB20190320A, FRB20190322A, FRB20190423D, FRB20190519G and FRB20190612A. Recomputing the boxcar search, eligibility, three smoothings, direct DFT skill, complex projection and paired statistics gave 31,008 numerical checks against the archived scores, including bootstrap checks. Maximum absolute discrepancy was below 5.1 × 10⁻¹¹.

Both directions were averaged within each of 54 eligible events on 44 calendar dates. Intervals below are 2.5–97.5 percentiles from an independent 20,000-draw implementation, either resampling pairs by event or resampling dates with all constituent pairs. Calendar grouping is a sensitivity test. It cannot certify independence of sources.

| Disjoint statistic | Estimate | Event interval | Date interval | Positive events |
|---|---:|---:|---:|---:|
| Relative loss reduction | 10.49% | 4.42–18.52% | 4.78–18.00% | 36/54 |
| Skill gain above Nyquist | 0.03746 | 0.01467–0.06691 | 0.01538–0.06504 | 28/54 |
| Alias agreement minus shuffle | 0.21359 | 0.14090–0.28979 | 0.14553–0.28734 | 42/54 |

Timed and blind mean losses were 0.30645 and 0.34237. Mean high-frequency skills were 0.08434 and 0.04688. The skill difference has median 0.00081, one tie and one-sided sign-test probability 0.392. Gains in the mean are much clearer than a claim about a typical burst. Mean direct agreement was 0.20796, median 0.12777, against −0.00563 shuffled, −0.03783 reversed and −0.00914 delayed eight ticks. Mean over 32 additional shuffles was −0.00107.

Dropping any of four individual events takes gain below 10%. Dropping FRB20190425A gives the minimum 8.34%, and dropping the entire June 12 date gives 8.37%. The largest three absolute loss improvements, FRB20190612B, FRB20190425A and FRB20190411C, account for half the summed positive improvements. Removing all three gives 5.05% loss improvement and +0.01695 skill. Including all 59 measured events gives 8.22% and +0.03358. Each split direction on its own clears 10% narrowly.

Full-band timed loss beat blind by 15.02% and classical_pair by 5.23%. Reselecting the best conventional comparator in each bootstrap gives an interval of −6.29% to 15.43%. Disjoint classical_pair has lower mean loss than timed, 0.30050 versus 0.30645. There is no established need for learning here.

## What was requested before the lock

The logged HDF5 metadata requests were block-aligned. Of 271 pre-lock beam ranges, 118 intersected the contiguous power dataset, totaling 7,334,808 requested bytes across all 60 events. Of these, 25 ranges intersected the chosen strip on 23 events, totaling 1,199,574 bytes. These counts use range intersections, regardless of decoding or transfer success. The reviewed metadata path in trial/cutout.py inspects dataset properties and reads frequency and clock fields. It does not index power values.

Only two nominal time windows intersected these requests. Before quality cuts, counting both polarizations, FRB20190213D had 51,024 overlapping bytes in the full 48 ticks and 39,504 in the central 32. FRB20190502B had 31,008 and 19,488. Off-window values could still enter a later channel screen. Removing both events leaves 52 eligible with 11.26% gain. Excluding every selected-strip byte overlap leaves 32 eligible of 37 with 16.29% gain, +0.05943 skill and 0.26900 agreement. Both post hoc subsets meet the numerical timing conditions. This does not undo the acquisition discrepancy. Future replications can restrict metadata reads to exclude the entire power extent.

## Clock, geometry and sign

- Restoring the dispersion term at each coarse center places the timestamp on the half-tick lattice to within 0.469 ns. The 48-sample relative grid deviates by up to 7.55 ns from 384 frames per tick. High-rate frame differences agree with the relative time metadata to 0.238 µs. Rounding placement to 12-frame bins can cost 15.36 µs. The midrange correction shared across all channels is material, varying from 0.010 to 0.996 ticks.
- I recovered the forecast channel assignment by integer nearest beam ID. Nearest opposing beam centers were always 0.78125 MHz apart. The coarse masks were disjoint and the 180 rectified binned inputs reproduced exactly at float32 precision. Common full-band timing, fitted spectrum, receiver and event selection remain shared.
- For a real harmonic at F = u + 1 and samples at integer n plus d, multiplication by exp(−2πiu(n+d)) leaves exp(+2πid). I used a direct complex DFT at u, frequency-specific QR projection and an FFT with a bin-center phase rotation for the targets. Vector checks against the saved coefficients and controls were within 7.7 × 10⁻¹³. A synthetic mixture with a lower-band nuisance scaled by 10,000 recovered the injected complex coefficients to 3.4 × 10⁻¹¹. The aggregate disjoint agreement peaked at zero on a diagnostic ±0.75 tick grid in 1/16-tick steps. No lag was fitted for scoring.
- The high-rate archive here contains reduced targets, masks and receipts. The original power samples and selected post-screen channel lists were unavailable. I could check the geometry, source logic, frame mapping and agreement with the saved targets. I could not independently rerun raw frame averaging, screening, target assignment or absolute clock calibration. I did not retrain or rerun the network or inspect excluded identities.

The locked loss implementation floors squared model norm at 10⁻¹⁴ when fitting a nonnegative amplitude. Two tiny out-of-window comparators on FRB20190519E differ from the literal scale-free loss. At 0.10 ms, full tail_fold scores 1.00000 versus 0.96743 without the floor, and A gauss_phase scores 0.99999999 versus 0.999025. Neither is the selected comparator. The floor diagnostics are retained in derived.json.

## Additional challenges

These checks are exploratory and do not alter the decision.

- Replacing 12.5 MHz affine nuisance terms by quadratic terms in 3.125 MHz groups gives 0.20647 agreement against 0.01027 shuffled. Keeping only the central ID of each forecast triplet, an intentionally sparse alternative, gives 0.14912 against −0.01784.
- Pairing coarse and fine observations from different events gives mean 0.03218 across all mismatches. Sorting by the average catalog peak bin and exchanging adjacent events raises this to 0.10365. Correct counterparts win 37/54, with a 27-pair bootstrap interval of 0.03487 to 0.17969 for the difference. Common timing and similar shapes can generate appreciable agreement.
- Removing the complex span of the catalog template spectrum, F times that template and F² times that template from both vectors gives 0.05237 direct versus −0.02168 shuffled, with a paired contrast interval of 0.01992 to 0.12887. This flexible projection also removes real pulse information. The raw correlation should not be interpreted as uniquely recovered structure beyond the catalog fit. The registered fit-subtraction diagnostic gives 0.10156 versus −0.02452. None of these tests identifies a number of peaks or establishes physical resolution at the output bin size.

A later [direct check of eight original detector intervals](../erasure/README.md) addresses part of the limitation on raw screening. It was done separately after this review.

## Offline use

Python 3.12 and NumPy 2.5.5 were used with a single BLAS thread. Run from this directory. The supplied derived.json contains scores and diagnostics only. The second command alone regenerates the statistical tables from that file. The first and fourth require the original 60-event cache, including the original local ledger and request log for the first. Fresh timestamps change the ledger digest. The third uses trial/scores.json and derived.json. For another checkout, replace the relative root argument. Do not disable assertions.

~~~sh
python -B audit.py ..
python -B inference.py
python -B compare.py ..
python -B challenge.py ..
~~~

The outputs are derived.json, inference.json, compare.json and challenge.json. No raw signal or reconstructed waveform is included.
