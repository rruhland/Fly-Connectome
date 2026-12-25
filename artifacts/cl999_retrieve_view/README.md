# CL999 · Choose a past view by appearance

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/retrieve_view.py) · [Verification](../../scripts/continual/retrieve_view_score.py) · [Results](results.json)

**Choosing the closest measured example helped restore the original calibration. The advantage over learning from a single flight remains unproven.** Same four continuous [CL998](../cl998_session_play/README.md) histories. We inspected wrist features on this panel before choosing the method. Treat it as development evidence.

For each wrist image descriptor, find earlier views that match under the CL982 covariance model. Store the original optical measurement and view for every usable flight. Select by Mahalanobis distance under the within-mount covariance, recency or reverse distance. Add the same learned relative adjustment to the selected measurement. Never store a visual prediction as if it were measured. No labels tell the learner when a grip, mount or scene changes.

| Method | Pairs on 8 back at A | Hits back at A | Later pairs / through fourth on 20 | Later hits | Mean absolute tilt back at A |
|---|---:|---:|---:|---:|---:|
| Closest | 6 | 21 | 11 / 6 | 45 | .43° |
| Most recent | 2 | 15 | 6 / 5 | 38 | 1.45° |
| Farthest | 1 | 10 | 4 / 4 | 32 | 2.02° |
| CL998 one flight and visual updates | 5 | 23 | 10 / 7 | 47 | .34° |
| CL998 updating filter | 2 | 15 | 7 / 5 | 39 | 1.53° |

- On the first return closest recalled two successful pairs vs zero most recent. On the eight offers at B, closest reached four pairs vs three most recent and two farthest. Across later offers it gained five pairs over most recent without losing any. Removing the largest single hit gain on returning to A still left three extra hits.
- Against the one-flight control the only extra pair came on 99813. One fewer fourth and two fewer active hits overall. Three missed starts in each condition, no early or held activation. The common first drop yielded one successful pair across the four sessions. [CL998](../cl998_session_play/README.md) explains the two-second censoring, supervised preparation, single continuing actuator per session and passive opening.
- Measured over 20.37 matched seconds vs most recent, turns/s 15.12 vs 14.83, rapid turns/s 2.16 vs 2.11, speed 15.28 vs 15.09°/s and median jerk per speed 696 for both. Two post-return motion flags vs one most recent. Keep as a candidate for a new recurrence test with new camera mounts and irregular time between switches. The learner still depends on the old observation being identifiable.

Run `python -m scripts.continual.native_batch retrieve_view 0 1 2 3` then `python -m scripts.continual.retrieve_view_score` with CL998 dependencies. 334.92 Python CPU seconds for successful generation and scoring excluding Node.
