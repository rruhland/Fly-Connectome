# CL1644 · Preserving confidence in earlier practice

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/wrist_precision.py) · [Tests](../../tests/test_wrist_precision.py) · [Predictions](results.json.gz) · [Hashes](files.sha256)

**Retaining feature-specific confidence helped the updating model on all three sets of simulated ball drops. Freezing the practice model still worked better on two sets.** The wrist image alone remains an unreliable substitute for a missing external observation near a rebound. Keep these predictions diagnostic.

## What changed between drops

As in [CL1643](../cl1643_wrist_bridge/README.md), practice on three other rooms per camera setup. Estimate the vertical change of the ball in the external view from a wrist image, timing and measured joint position. Each new offer supplies its own paused centers and radii. Each host read gets its predictions before that read can teach the observer. Only paired, measured positions with a fresh wrist observation can teach it. No backpropagation.

CL1643 carried the fitted coefficients to this setup and discarded the relative strength of practice in different directions. Here the full observer keeps the nine by nine ridge matrix and response vector from 263–270 practice measurements. Two controls scale both by one third or use a diagonal matrix with equal diagonal entries and the same trace as full. All start at the same coefficients as the frozen observer. The cold learner starts from the scaled vertical wrist displacement. Both the room and the test panel start fresh. Within each session all variants except frozen learn from every eligible measurement, including the current fall.

## Hidden external positions

Reproduce [CL1642](../cl1642_flicker_play/README.md)'s capped arm and repeat with the [CL1613](../cl1613_camera_brake/README.md) mixed and inward histories. The two additional sets hide one, alternating or three successive detections at the first stamp of 200 ms or later. Each forecast uses the last paired external center from an earlier read as its anchor. Hidden detections stay out of every later update and derived feature. Other measurements and movements follow the archived simulation, including consequences of earlier unmasked actions in CL1613. These results measure conditional prediction. No actions changed.

The first panel reproduced all frozen, cold and mean-only forecasts at the removed centers within 1e−9 pixels. Of 24, 48 and 31 assigned centers, two, two and one were already absent. One additional mixed center had no wrist pairing. The rest were all graded. Held controls are outside these totals.

| Model | CL1642 • 22 | Mixed • 45 | Inward • 30 |
|---|---:|---:|---:|
| Cold | 23.36 / 11 | 20.26 / 16 | 18.78 / 12 |
| Frozen practice | **17.40 / 5** | **18.11 / 16** | 17.21 / 10 |
| Transfer coefficients only | 21.39 / 9 | 20.17 / 18 | 17.24 / 12 |
| Transfer full ridge state | 17.77 / 6 | 19.80 / 15 | 16.65 / 10 |
| One third | 18.28 / 6 | 20.25 / 19 | **16.29 / 11** |
| Equal precision on all features | 18.20 / 6 | 19.84 / 17 | 17.02 / 10 |
| Scaled wrist motion alone | 18.17 / 6 | 22.79 / 18 | 19.98 / 8 |

Cells give mean absolute vertical error in pixels and the number beyond one paused ball radius. Full beat equal precision by only 0.04–0.44 pixels. The full observer beat frozen in each inward comparison omitting one room at a time. On mixed, only removing room zero reversed the frozen advantage, by 0.04 px. The test required gains on **both** additional panels. Across first offers, full scored 10.57, 25.44 and 10.33 px against cold at 17.80, 20.04 and 24.55. Launches differ on later offers, preventing a causal interpretation of first-to-later changes.

Full got 21, 41 and 28 directions right. Worst errors were 67.5, 66.6 and 61.7 px. Five of seven sign errors were upward displacements in the external image. On 164220 the ball was 14 pixels above its last observed position while the prediction was 53 below. A wrist estimate should be tested specifically on evidence of a change of direction before considering its use for play. The existing visual expiry is unchanged.

To reproduce in a separate copy with this result absent, run `python -m scripts.continual.wrist_precision` with one BLAS thread. Run `python -m pytest -q tests/test_wrist_precision.py` for a full forecast replay and checks that changing the hidden positions cannot teach the learner. Prediction and scoring used 0.83 CPU seconds.
