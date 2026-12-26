# CL1553 · Earlier preparation let one recovery cover four rebound models

[Protocol](PROTOCOL.md) · [Primary search](../../scripts/continual/law_conflict.py) · [Results](results.json) · [Follow-up](FOLLOWUP.md) · [Opening comparison](../../scripts/continual/law_conflict_opening.py) · [Results](followup.json) · [Tests](../../tests/test_law_conflict.py)

**The initial search failed on all three releases. A post hoc search from a different opening retained the best prior scores across four laws on all three.** This shows an opportunity to practice coordination without classifying the material. The result required a privileged search per release, came from one setup and left little room near the rim. The movements reversed more often than the archived player. No promotion.

## What had seemed to require identifying a material

On 150219, 150220 and 150221 in [CL1549](../cl1549_impact_law/README.md), the [CL1517](../cl1517_contact_budget/README.md) movement optimized freely from activation gave robust powered pairs with speed-dependent rebound. Disk recoil alone removed even the powered second strike on each. The archive earned one on every law. For a single movement on each release to keep all prior best scores it must earn a powered second with every law and a powered third with speed dependence.

The laws are constant .62, speed dependence alone, off-center recoil alone and both together. Match their reference to the archived nominal opening, then freeze per release. Each score is the minimum powered run across two arm responses and three initial spins. Count from contact two, requiring lift above 50 mm/s and rise at least 45 mm with impact before archived expiry. A second comparison calibrates the same laws once at .62 for central impacts at 2 m/s. All five original comparisons retained the same robust scores on the three offers under both calibrations.

| Movement per release | Fixed | Speed | Recoil | Both | All targets met | All targets, central calibration |
|---|---:|---:|---:|---:|---:|---:|
| Archive | 3 | 3 | 3 | 3 | 0/3 | 0/3 |
| CL1517 free | 3 | 6 | 0 | 3 | 0/3 | 0/3 |
| Archive opening, speed-only search | 2 | 3 | 2 | 2 | 0/3 | 0/3 |
| Archive opening, all laws | 3 | 3 | 3 | 3 | 0/3 | 0/3 |
| Free opening, all laws | 3 | 6 | 3 | 3 | 3/3 | 2/3 |
| Start from free, edit at activation | 3 | 6 | 3 | 3 | 3/3 | 3/3 |

The four middle columns sum robust powered hits across three offers. No robust triples. The last two rows are exploratory. The best earlier scores were matched, never exceeded. No displaced scores against the archive for either follow-up movement. The central check lost the speed-dependent third on 150220 when the free opening was held, while the speed-only search from the archived opening gained that third but missed all other laws there. Nominal ordinary contacts for the free opening follow-up were 9/10/11/10 across laws against 9/9/8/11 on the archive.

## Where the extra hit came from

The primary search edited pitch rates starting at the archived first public velocity reversal. On 150219 and 150221 neither speed-specific nor simultaneous practice touched the third ball in any of the six speed-dependent trials. On 150220 speed-specific practice reached all six third contacts but the worst rise was 41.95 mm. The simultaneous search merely repeated the archive score. The planned screen required two releases.

The follow-up initialized with the free trajectory and held it until the same command index or allowed edits from activation. All three free movements differed from the archive on the very first authorized write. Under speed dependence their nominal first rises went from 71 to 86, 65 to 65 and 66 to 82 mm respectively. On the two missed third touches, free coordination also moved the second impact inward by about 9 mm. Initializing the search and changing earlier movements together cannot distinguish the effect of each.

| Release | Worst second lift with recoil, before → after (mm/s) | Worst rise there (mm) | Worst third rise with speed dependence (mm) | Largest third radius there (mm) |
|---|---:|---:|---:|---:|
| 150219 | 113 → 162 | 43.0 → 49.4 | 50.8 → 52.0 | 70.0 |
| 150220 | 148 → 183 | 42.8 → 47.2 | 51.4 → 45.8 | 70.6 |
| 150221 | 153 → 231 | 40.1 → 50.3 | 48.8 → 52.4 | 72.1 |

Before is CL1517 free. After keeps its opening. In each case the worst second radius increased slightly. **The correction supplied more upward speed at the second impact while preserving enough timing and lateral reach at the third.** At the third only 3.9–6.0 mm remained to the 76 mm edge. One worst rise cleared the 45 mm criterion by under 1 mm.

## Motion and cost

Keep the original activation, expiry, pan and roll, both 34-count position limits, eight-count steps and CL1517 acceleration projection. Hold after expiry. Each search uses 18 generations of 96 movements with simulator outcomes, one trajectory across all included stresses. Rank worst run first, followed by the gap to prior scores, next-hit margin and a jerk cost. The index of the original observed reversal may differ under a new movement. Do not infer optical availability or safety on those branches.

| Movement | Issued speed / jerk per speed | Measured speed / jerk per speed | Measured turns / rapid | Hold travel |
|---|---:|---:|---:|---:|
| Archive | 23.63 / 655 | 16.23 / 598 | 14 / 2 | .14 |
| CL1517 free | 23.88 / 823 | 14.14 / 836 | 39 / 11 | 2.36 |
| Archive opening, speed | 24.38 / 696 | 18.99 / 558 | 20 / 1 | .93 |
| Archive opening, all | 24.35 / 586 | 17.00 / 504 | 17 / 2 | .08 |
| Free opening, all | 22.04 / 818 | 14.21 / 748 | 36 / 9 | .57 |
| Free, edit at activation | 24.27 / 768 | 15.05 / 717 | 35 / 9 | 1.26 |

CL1517 measurements over five axes, speed in °/s, jerk per speed in s⁻², hold travel in degrees over the next 500 ms. Medians except turn totals. The archived player remains smoother than either successful follow-up. A useful direct learner would need to retain that motion quality and achieve a larger edge margin on different installations before this becomes a play result.

One numerical thread, primary search 22.33 CPU seconds, follow-up 44.64 including compilation. Run from the project root with the corresponding outputs absent. Twenty-four combined CL1549, CL1553, CL1517 and CL1522 tests passed. No hardware, new activations, deployed trajectories or online learning comparison.

```sh
python -m scripts.continual.law_conflict
python -m scripts.continual.law_conflict_opening
python -m pytest -q -p no:cacheprovider tests/test_law_conflict.py tests/test_impact_law.py tests/test_contact_budget.py tests/test_desk_energy.py
```
