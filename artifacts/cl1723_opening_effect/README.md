# CL1723 · Better predictions of a movement's effect, lost third lifts

**Keep the prior player.** An opening decision correctly predicted 41 of 42 nonzero changes in sideways velocity on separate original-arm films, yet lost three net powers. Knowing how a joint change moves the next landing helps only when the motor also knows where the unchanged landing is headed. A second problem is what the correction costs on later contacts.

[Protocol](PROTOCOL.md) · [Readout](../../scripts/continual/opening_effect.py) · [Practice](../../scripts/continual/opening_effect_fit.py) · [Model](fit.json.gz) · [Comparison](../../scripts/continual/opening_effect_score.py) · [Results](results.json.gz) · [Tests](../../tests/test_opening_effect.py)

## Decide once during the fall

Use the [CL1721](../cl1721_steering_room/README.md) 96 practice situations on 24 CL1693 films, reissuing the baseline and all 312 activation alternatives. Verify nominal 45 and 50 mm scores, outgoing y speed at physical contact two, and rapid measured and issued pitch turns. Learn from 29,134 of 30,048 movements with a second contact and measurable third crossing, including crossings outside the face. Preserve the missing entries. These are assisted simulated targets.

For each action, fit ridge regressions for the change in second outgoing y speed and signed third crossing offset relative to the moving paddle, using only shared observations as targets. Fit separate regressions for the baseline levels. The activation inputs are the first-to-latest slope of the available falling marks below −.1 m/s vertical speed, latest y, mean pitch encoder, forecast horizon, estimated incoming speed and the [CL1710](../cl1710_delay_readout/PROTOCOL.md) response summary from that offer's ordinary preparation. There is no explicit spin, material, actuator or camera identifier. The ordinary online encoder observer stays active.

Predict the change in reward from pre-expiry powers at 45 and 50 mm, their first-lift indicators, the timing minimum at 45 mm, displaced wins, additional rapid turns and tail travel. Add half the predicted reduction in squared error on each lateral target at scales of 200 mm/s and 76 mm. Compile to quadratic scores. The direct readout selects a bounded rate bias or zero from the current observation, with no rollout. The chosen rate correction begins immediately or after two reads and lasts two or four reads, subject to the original feedback, clipping and expiry. The first decision uses no later image. In practice this gave 112 vs 101 powers at the same original memory prefixes.

## Separate film histories

Freeze before the [CL1680](../cl1680_shared_opening/README.md) and [CL1684](../cl1684_opening_replication/README.md) comparison. Use all 48 prior films as recorded and twice with actuator reassignments under the previous CL1710 practice generator. Those 96 share images with the 48 originals. Carry each actor's encoder learning chronologically and restart before each setup. Keep both inactive films and their reissues. All original prior commands and impacts replayed. The full correction changed issued commands on 45 of 48 and 90 of 96, with a two-read delay chosen on 37 and 72 active offers respectively.

Count consecutive powers from physical contact two while active, speed above 50 mm/s and rise at least 45 mm. High requires 50 mm. Floor sums the minimum for each release over nominal and ±10 ms at 45 mm. First sums the powers on each history's first offer. Turns are measured / issued rapid pitch reversals. The controls erase the steering term, reverse the predicted baseline drift within it or use the highest average practice choice. Input removals zero the indicated feature in the full readout.

| Actor | Powers original / changed | High | Floor | First | Turns original | Turns changed |
|---|---:|---:|---:|---:|---:|---:|
| Prior | 60 / 109 | 55 / 107 | 52 / 100 | 10 / 18 | 18 / 22 | 43 / 43 |
| Full | 57 / 112 | 52 / 106 | 53 / 102 | 10 / 17 | 23 / 33 | 51 / 56 |
| Erase | 56 / 106 | 53 / 102 | 53 / 102 | 10 / 17 | 21 / 24 | 47 / 50 |
| Reverse | 57 / 107 | 54 / 102 | 53 / 97 | 10 / 17 | 21 / 21 | 47 / 48 |
| Fixed | 59 / 108 | 54 / 104 | 55 / 100 | 10 / 18 | 19 / 16 | 43 / 35 |
| No Ready signal | 56 / 112 | 50 / 108 | 51 / 95 | 10 / 19 | 21 / 37 | 48 / 62 |
| No slope | 56 / 109 | 51 / 103 | 52 / 99 | 10 / 18 | 20 / 34 | 49 / 58 |
| No pitch | 55 / 105 | 52 / 99 | 50 / 99 | 10 / 17 | 17 / 28 | 46 / 55 |

On original arms the full motor gained one and lost four. Runs reaching one / two / three fell from 43 / 16 / 1 to 41 / 15 / 1. It lost opening lifts on 167824 and 168421. On changed arms six gains and three losses took 76 / 30 / 3 to 77 / 32 / 3. The net gain by camera group was +1 / 0 / 0 / 0 / +1 / +3 / 0 / −2. Omitting the best group erased it. At 50 mm it gained five and displaced six. Neither panel reached four or eight. Peak measured pitch travel over the available tail of up to 16 reads rose 2.96 → 2.99° and 3.64 → 3.70°. These fixed-image reissues cannot assess effects on subsequent images.

## What transferred?

Return to identical prior memory before each decision. Score only observed baseline and candidate targets. Compare absolute errors of predicted changes to predicting zero. The last column counts correct signs among nonzero changes in the selected action. Across all alternatives, average within each eligible offer first.

| Predicted change | Eligible | All alternatives, zero → learned | Selected, zero → learned | Selected sign |
|---|---:|---:|---:|---:|
| Original speed, mm/s | 44 | 34.35 → 14.97 | 35.58 → 13.82 | 41 / 42 |
| Original third offset, mm | 44 | 7.52 → 4.65 | 8.18 → 4.39 | 41 / 42 |
| Changed speed, mm/s | 89 | 35.04 → 17.77 | 43.93 → 22.40 | 77 / 84 |
| Changed third offset, mm | 89 | 8.03 → 5.43 | 9.90 → 5.62 | 77 / 84 |

Predicting the uncorrected departure remained much harder. Speed error was 93.67 / 101.86 mm/s vs 111.69 / 118.25 predicting zero, and third offset error 39.23 / 40.44 mm vs 44.18 / 47.71. The model predicts a **difference** much more precisely than the reference value it needs for steering.

## Exploratory checks

[Forecast substitutions](DIAGNOSIS.md) · [Code](../../scripts/continual/opening_effect_diagnosis.py) · [Records](diagnosis.json.gz)

Fix prior learning until each activation. The full readout now gets 57 / 111 because one extra pair on 167812 had depended on earlier changes in the encoder history. Using only the intercept of each learned effect gives 58 / 112 even though its mean speed effect errors are higher at 19.13 / 21.52 mm/s. Supplying actual action effects leaves 57 / 111. Supplying true uncorrected speed and landing gives 62 / 113. Giving both kinds of truth gives 62 / 117, with three / five displaced powers. These substitutions leak future simulation information and still retain the estimated utility term. They cannot establish physical reachability limits or support deployment.

Handing the later two rising marks to the activation decision in hindsight gave 61 / 111. Applying the same selected bias starting at their actual arrival plus the chosen lag gave 55 / 91, with six / 21 displaced powers. This comparison tests timing for a motor learned for the opening. A separately learned late motor could behave differently.

[Additional films](EXTRA.md) · [Code](../../scripts/continual/opening_effect_extra.py) · [Records](extra.json.gz)

Reissue the frozen readout on 24 CL1705 prior films after the main comparison. Preserve 24 first lifts and 11 pairs, but lose three of five triples (170503, 170520, 170530). Powers 40 → 37, high 39 → 34, floor 39 → 36. Selected speed effect error fell from 39.11 to 21.85 mm/s while the uncorrected speed estimate was worse than zero (106.08 vs 75.42). The next opening study should check a better source of reference direction and preserve later recovery before selecting a correction.

## Reproduce

Use the CL1710 environment and one numerical thread. Run in a disposable checkout without these generated records. CPU seconds including children were 8.48 for practice, 13.40 for the comparison, 15.29 for substitutions and 18.98 for CL1705, 56.15 total excluding inspections and tests. CPU receipts affect downstream hashes. Three tests passed.

```sh
.venv/bin/python -m scripts.continual.opening_effect_fit
.venv/bin/python -m scripts.continual.opening_effect_score
.venv/bin/python -m scripts.continual.opening_effect_diagnosis
.venv/bin/python -m scripts.continual.opening_effect_extra
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_opening_effect.py
```
