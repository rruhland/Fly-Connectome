# TT496 · Does a short observation sequence choose a better correction?

No. Across eight fresh complete native points, the unchanged TT487 made **49 legal returns, median 4.5**. The sequence-matched controller made **24, median 3**. Both touched all eight identical playable opening balls and paid the same seven. The altered controller produced three genuinely longer points, but four worsened. Neither policy had a missing opening feed. Keep TT487 unchanged.

| Native point outcome | TT487 | Sequence match |
|---|---:|---:|
| Legal returns | 49 | 24 |
| Physically answered returns | 48 | 24 |
| Legal point winners without a reply | 1 | 0 |
| Failed playable openings / zero points | 1 | 1 |
| Compact total / median | 26 / 5 | 17 / 4 |
| Lateral total / median | 23 / 4.5 | 7 / 2 |
| Longest ordinary point | 14 | 7 |

All eight incoming first balls match exactly through powered far departure and near bounce. The sequence controller used its history on 3,050 native clocks and began changing a signed command on every point. It extended one compact point from two to seven and two other points from two to three. It shortened two 14-return points to two and three. The largest decline also lost the original unanswered legal winner. The changed first departures induced different later balls, so the whole-point regressions do not prove a lost action on an identical later receipt. All points reset independently. These are not win-carry streaks. [Complete scores](transfer.json) · [Exact receipt and reward audit](exact-pairs.json)

## What changed

TT487 already fits a correction to the same direct joint-reference field used by the planner teacher. TT496 keeps those targets, the full teacher key bank and the same 60-neighbor local affine solve. It starts with 120 nearby **current** observations. It compares changes in camera position/velocity and encoder position over the previous two, four and seven clocks. Each distance can use a small, ordered stretch in the **past** of the training candidate, then the regression emits only the correction at that candidate's present key. Incomplete history falls back to the original current-state lookup. No latent stroke families, teacher search, native parameters, future tape controls, score phase or clock index enter the near player's inference. The actual TT478 opponent responds independently throughout.

This is not TT486's sticky mode selector around TT458 or TT492's reweighting of the current observation. The hypothesis is that two nearly identical current poses have distinguishable observed approaches and thus require different current corrections. The result does not support this short history as a reliable discriminator. On release-excluded teacher data, final-eight-clock signed motor RMS improved from .4196 to .4131 averaged across releases, but strong opposite-direction errors went from 2,166 to 2,177 of 10,560 axes. Two releases with one paid contact each accounted for the nominal RMS improvement. On the other ten it went from .4279 to .4300. In that contact-window comparison 3,265 of 3,328 sampled controls changed by more than .01 on at least one axis, so this was not a neutral retrieval. The native impact clock was used only to stratify this diagnostic, not for fitting or play. [Release-excluded diagnostic](teacher-diagnostic.json)

## Reproduce

Use the configured native environment and one BLAS thread. Run these as separate commands. The grade and the court process each initialize only one world. Every court launch verifies the exact ready encoder state. Before and after all 16 held points, TT487 reproduced the original commands, placements and events of its 12-return point at 10151 exactly. [Before](sentinel-before.json) · [After](sentinel-after.json)

```sh
python -m scripts.experimental.tt496_observed_sequence seal
python -m scripts.experimental.tt496_observed_sequence grade --core 2
python -m scripts.experimental.tt496_observed_sequence play --core 2
python -m scripts.experimental.tt496_sequence_audit
```
