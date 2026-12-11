# TT617 pre-contact impulse stability

The diagnostic stopped at the prespecified gate. Lower variation in the pre-contact impulse proxy ranked legal strokes ahead of matched faults 50.38% of the time after giving each informative parent equal weight. The gate required at least 65% overall and above 50% in both widths and the ordinary group. The compact and ordinary groups also missed their thresholds.

| Group | Informative parents | Matched legal/fault pairs | Parent-average concordance |
| --- | ---: | ---: | ---: |
| All | 39 / 64 | 735 | 50.38% |
| Compact | 21 / 32 | 362 | 46.14% |
| Lateral | 18 / 32 | 373 | 55.32% |
| Ordinary | 20 / 32 | 361 | 45.34% |
| Deep paid, descriptive | 9 / 16 | 131 | 69.30% |
| Actual fault, descriptive | 10 / 16 | 243 | 43.43% |

All 832 strokes crossed the public 0.24 m gap and received a stability rank. The crossings preceded all 776 recorded paddle contacts by 2.125 to 10.25 ticks, with a 3.125-tick median. All 307 faults were eligible for the matching procedure, including 154 without a visible exit and 56 without paddle contact. Of the 179 faults with an eligible legal match, 54 lacked a visible exit and 12 lacked contact. The matching rule limits the result to strokes with comparable current closing speed and face angle. Homogeneous-outcome parents contribute no legal–fault pairs.

The proxy measures three public samples and holds the crossing ball position and velocity fixed within each stroke. It depends on the calibrated paddle map and finite differences, and leaves out tangential and spin effects. The estimated association applies to these saved arrivals and 13 fixed options.

The protocol records the calipers and decision rule fixed before examining the outcome comparisons. The results include the gate, parent-level comparisons and input hashes. The acquisition hash uses basename order and a UTF-8 line of `basename SHA256` for each compressed acquisition. The stroke data contain all ranks, outcomes and match flags. [Protocol](protocol.md) · [Results](results.json) · [Stroke data](strokes.csv)

From the repository root, run the diagnostic and focused tests with the existing environment.

```sh
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m scripts.experimental.tt617_impact_stability
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_tt617_impact_stability.py tests/test_tt602_motion.py
```
