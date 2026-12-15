# CL166 · Which strokes can teach a collision response?

[Protocol](PROTOCOL.md) · [Public readout](../../scripts/continual/impact_readout.py) · [Grader](../../scripts/continual/impact_readout_score.py) · [Results](results.json)

A fifth departing stereo observation, brought back to estimated separation by undoing gravity and drag, was the most accurate velocity label. Among the 300 contacts with all three observations, the median / 90th percentile vector errors were **.032 / .054 m/s**, compared with .103 / .725 for the corrected first and 2.158 / 2.372 for the raw fifth. These are post-stroke measurements. The archive has 176 opening shots, 245 earned replies and one continuation serve.

| Native archive | Readable / attempts | Median error, m/s |
|---|---:|---:|
| CL144 opening | 78/80 | .027 |
| CL144 earned | 46/103 | .034 |
| CL152 stock | 58/84 | .027 |
| CL163 sweep player | 73/97 | .033 |
| CL087 rotated grips | 20/26 | .038 |
| CL088 rotated grips | 24/31 | .033 |

All 246 legal returns produced a usable fifth label, as did 54 of 85 contact faults and none of the 91 misses. There were 29 native departures at or below the forward visibility threshold. A rule requiring optical disk entry would exclude 13 legal returns. Keep a separate channel for missed contacts and censored faults. In 137 stock contacts the median errors of incoming velocity and normal surface speed were .022 and .075 m/s. The surface approximation omits rotation about the face normal. Flight correction assumes table gravity and drag, with no direct spin measurement.

The grader alone uses physical events. Launch identifiers and outcomes are for grouping and evaluation. Corrected velocity clears the readout test. Neither pre-action prediction nor a behavioral gain follows from it.

Run from repository root with the project environment and PYTHONPATH=.:src using python -m scripts.continual.impact_readout then python -m scripts.continual.impact_readout_score. Extraction took 2.26 CPU seconds.
