# Reproduce EchoBounds

## Start with the released numbers

Use Python 3.12. The first verification needs only NumPy 2.5.5 and SciPy 1.18.1. The build script for the page uses the standard library. The interface test runs under Node.js with its built-in modules. All commands start at the repository root unless indicated. Leave assertions enabled.

~~~sh
python -m pip install -r requirements.txt
python -B explore/audit.py
python -B explore/build.py --check
node explore/check.cjs
~~~

The first check pins six source records by SHA-256. It recomputes the four loss comparisons, eligible events, paired 20,000-draw intervals with conventional method reselection, spectral contrast and 13 ranking comparisons. It uses released per-burst measurements rounded to ten decimal places, with a tolerance of 0.0000002 for the recomputed summary statistics. The viewer must agree byte for byte with the source and derived profiles. Its Node test exercises display logic and interactions with a simulated document. It cannot certify browser rendering.

Expected guarded gains are 0.104915 and 0.069413 relative to the blind network. The gains against the best conventional estimator in each block are −0.019829 and −0.071588. The later eligible set has 25 members and fails four priority criteria.

The PDF is reproducible with the optional dependencies below. Keep the font versions fixed for an exact match.

~~~sh
python -m pip install -r requirements-note.txt
python -B note/build.py --check
~~~

## Original records and predictions

The next steps are optional and require access to CHIME/FRB. The [intensity products](https://doi.org/10.11570/25.0066) and [beamformed observations](https://doi.org/10.11570/23.0029) remain with the providers. Review their terms and the [first](trial/PROTOCOL.md) and [later](later/PROTOCOL.md) protocols before retrieval. Use one process at a time. Leave at least 6 GB free in addition to the cache. Use an environment with PyTorch 2.10.0, installed for the host following the [PyTorch instructions](https://pytorch.org/get-started/locally/). Inference can use the CPU. The reference local installation ran Windows x64, Python 3.12.14 and PyTorch 2.10.0+cu128. Single-threaded BLAS reduces numerical drift. Raw checks are strict. Library versions, OS arithmetic, remote file revisions or server range policies can prevent an exact replay.

The first block's forecast and measurement stages share a 13 GB transfer ceiling. The original implementation uses aligned metadata reads that can include adjacent power bytes in the downloaded blocks. Its scorer never uses that adjacent content during prediction. See the [audit](review60/SUMMARY.md) and [independent reconstruction](erasure/README.md) for the extent, limitations and byte-exclusion check. Replaying the original order reproduces that limitation.

~~~sh
python -B trial/run.py integrity
python -B trial/run.py forecast
python -B trial/run.py measure
python -B trial/run.py check
~~~

The later block first ranks the slow data. It then freezes the forecast before reducing the detector output. A 6.8 GB download ceiling covers the three stages. The [coverage repair](coverage/REPAIR.md) preserves the frozen primary calculation and handles the missing optional diagnostic. Use its check command for the final scoring step.

~~~sh
python -B later/execute.py verify
python -B later/execute.py priority
python -B later/execute.py predicted
python -B later/execute.py outcome
python -B coverage/replay.py check
python -B explore/residual.py
~~~

The last step needs both caches. It verifies all 477 error profiles over 80 records with usable whole-band measurements. The excluded rows also stay visible. A new run creates its own ledger with wall times and hashes. The study record and freeze commands were one-time operations. Keep the supplied manifests and committed outcomes unchanged.

## Independent tests and earlier work

* [Independent audit](review60/SUMMARY.md) includes an implementation of the scoring calculations and sensitivity tests. The inference and comparison scripts can run on a disposable copy using the included derived records. The request audit needs the original local ledger to attest to the original access order.
* [Power exclusion and detector checks](erasure/README.md) document the second acquisition. The exact metadata ranges and eight raw detector comparisons have their own network limits.
* [Development](sampling/README.md), [frequency and estimator comparisons](sampling/FOLLOWUP.md) and [independent T4 replication](sampling/cloud/README.md) describe the smaller studies. The precomputed weights suffice for the held evaluations. Neither a cloud account nor training is needed for the released score checks.
* [Echo limits](ECHOES.md) and [cadence analysis](cadence/README.md) contain the earlier model assumptions and their separate verification commands.

External data and caches are deliberately absent. All aggregate losses are dimensionless. A fractional loss reduction of 0.10 is a 10% reduction in mean normalized loss.
