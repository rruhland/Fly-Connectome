# CL917 · A later camera estimate rescued only three of 41 long-history failures

[Protocol](PROTOCOL.md) · [Native states](../../scripts/continual/stroke_states.py) · [Interventions](../../scripts/continual/stroke_attribution.py) · [Score](../../scripts/continual/stroke_attribution_score.py) · [Results](results.json) · [Tests](../../tests/test_stroke_attribution.py)

The current player only revises its movement with four or fewer consecutive inward readings. Giving it the later optical measurement at cue time rescued one of 20 faults with longer histories on [CL909](../cl909_intercept_games/README.md) and two of 21 on [CL914](../cl914_stroke_replication/README.md). Neither the extra observation nor refitting the teacher creates enough useful new actions to explain the plateau.

Replay both carry histories to every cue, capture the physical state and reissue the prescribed motion until recovery. Check contact and legal outcome against the actual shot. Each proposed 46-cycle movement is graded independently, with a stable win requiring the same success at the original and both ±1 mm release-height perturbations. Changing a movement also changes subsequent play. Counts below are matched interventions, never a streak estimate.

| Long histories, 290 approaches | Legal | Saves | Displaced | Stable |
|---|---:|---:|---:|---:|
| Current or initial estimate | 249 | 0 | 0 | 232 |
| Later measurement given early | 252 | 3 | 0 | 234 |
| CL907 teacher at cue | 249 | 1 | 1 | 231 |
| Teacher with later measurement | 251 | 4 | 2 | 231 |

Changing one integrated joint target by ±.06 rad or timing by ±.5 cycles gave at least one legal alternative for only one and four faults per panel. These 12 choices use hindsight to report availability. Neither expansion met its half-of-failures test. This finite set cannot establish physical impossibility. The later estimate remains an optical extrapolation. Even when the new estimate is right, the movement can still be wrong.

Across all 320 decisions carry returned 272, including 48 of 48 openings. Removing its optical correction lost 14 wins and saved none. Supplying the later estimate made 276. On the 36 decisions in games with one or two returns, the counts were 22 with carry and 24 with later information. Across low descending approaches, four of 24 became five. High approaches went from 71 of 85 to 73. These are simulated development records with the original task assistance. The measured geometry motivated [CL919](../cl919_landing_freedom/README.md).

Recorded CPU 666.29 seconds for retained runs. A premature batch stopped before the capture files existed. Reproduce in a disposable checkout with the [CL914 environment](../cl914_stroke_replication/README.md) and archived games. Use the committed cuts for subsequent studies since new timing changes their manifests.

```sh
python -m scripts.continual.native_batch stroke_states 0 1 2 3
python -m scripts.continual.native_batch stroke_attribution 0 1 2 3
python -m scripts.continual.stroke_attribution_score
```
