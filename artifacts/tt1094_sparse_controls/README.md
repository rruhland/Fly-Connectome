# Testing whether table tennis experience and online learning help

[Enrollment](protocol.json) · [Implementation](../../scripts/experimental/tt1094_sparse_controls.py) · [Results](summary.json)

The corrected model uses the actual camera capture time when estimating outgoing speed from the four most recent observations. It used no previous bounce updates at release. The frozen model keeps its table tennis memory, with online gravity, rebound and drift updates disabled. Cold replaces the table tennis body, lag and rebound estimates with the TT1072 nominal arm, zero lag and a neutral collision ratio, using the same movement rule. Original repeats TT1093's inconsistent time convention. All roles face the same eight new drops, with a 30 Hz wrist image delayed by 33 ms, six-axis commands at 60 Hz and separated physical flight checks.

| Model | Worn | Stiff | Survived 7 s | All bounces |
|---|---|---|---:|---:|
| Corrected online | 16, 21+, 21, 13 | 16, 24+, 10, 19 | 2/8 | 140 |
| Frozen | 21, 7, 17, 13 | 21+, 21+, 21+, 21+ | 4/8 | 142 |
| Cold | 1, 3, 2, 1 | 1, 3, 6, 1 | 0/8 | 18 |
| Original | 10, 8, 20+, 23+ | 25+, 14, 26+, 24+ | 5/8 | 150 |

A plus marks a censored trial. **The corrected policy beat cold on every paired count and missed the survival gate.** Removing all prior estimates together does not identify the source of the improvement. The frozen result prevents attributing the longer runs to the within-drop updates. Keep all four conditions in the record.
