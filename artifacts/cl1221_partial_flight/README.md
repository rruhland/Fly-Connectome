# CL1221 · Learn even when the return disappears from view

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/partial_flight.py) · [Replay](../../scripts/continual/partial_flight_score.py) · [Results](results.json) · [Tests](../../tests/test_partial_flight.py)

The side camera can sometimes supply a lesson even when the second low is missing. After the first accepted low, interpolate the first visible peak from three neighboring ball-to-face gaps. Double the time from the low to the peak to estimate a full flight interval. Normalize by the current falling time as in [CL1215](../cl1215_descent_clock/README.md). Apply the experience at the next activation. The peak estimate reads no later frames. A moving paddle, camera perspective and missing detections can break time symmetry.

| History | Full / peak lessons | Later visible lows | Frozen | Complete | Fill missing | Peaks alone |
|---|---:|---:|---:|---:|---:|---:|
| Desk 65 | 8 / 8 | 7 | 44.5 | 35.9 | 35.9 | 39.3 |
| Fixed CL1094 | 32 / 32 | 28 | 40.7 | 19.0 | 19.0 | 13.2 |
| Short CL1164 | 24 / 32 | 21 | 30.9 | 34.2 | 31.5 | 32.4 |
| Changing CL1219 | 24 / 25 | 21 | 36.9 | 39.7 | 41.2 | 42.4 |
| Steady CL1219 | 25 / 26 | 22 | 20.6 | 16.4 | 14.4 | 12.9 |

Mean absolute error in milliseconds to the next visible low, on later attempts with a forecast and an observed label. Complete uses only previous full intervals. Fill missing substitutes a peak estimate where the second low is absent. Peaks alone simulates tracking loss after peak confirmation on every attempt. Scoring uses the original observations. Camera interval labels differ from the motor's optical response labels. Desk 65 and CL1094 issued on every attempt, CL1164 on 32 and each CL1219 panel on 31 of 32.

- On the [eight archived activations](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65), peak confirmation preceded the next visible low by a median 79 ms. The 5.2 ms average benefit over frozen disappeared after removing the largest gain. No extra real lesson was available.
- On CL1164 the peak recovered eight additional lessons. On the paired CL1219 panels, the extra example was the same opening release 121910. Actual simulated second-contact error with peak memory vs frozen was 9.6 vs 27.6 ms steady and 44.0 vs 37.6 ms changing. The steady visible gain disappeared without the strongest setup. Only CL1094 passed both the physical and visible masked screens.
- Keep the complete-only offline default. Better observation coverage can reinforce an obsolete response. None of these estimates changed a command or established a real contact.

Reproduce with `python -m scripts.continual.partial_flight_score` and the existing Desk 65 Git object. Python CPU 2.75 s.
