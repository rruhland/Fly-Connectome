# CL1726 · Learn the next Ready correction from ordinary drops

**A single learned relationship transferred to all four new simulated setups.** After the first drop, absolute tilt at rest fell from 1.19° to .54°. The learner reached a pair on 13 of 24 drops against ten for the original. It gave up an opening and two triples. Both earned 36 powers. Keep the existing player.

[Protocol](PROTOCOL.md) · [Online calibration](../../scripts/continual/adaptive_level.py) · [Checks](../../scripts/continual/adaptive_level_score.py) · [Results](results.json) · [Tests](../../tests/test_adaptive_level.py) · [Robustness](../cl1730_readiness_margin/README.md)

![Tilt and playable repeat comparison](../cl1730_readiness_margin/alignment.svg)

### What changes on the arm in simulation

The first attempt is identical. After a visible arc, the learner uses [the practiced response](../cl1725_preparation_effect/README.md) to estimate which adjustment to the wrist reading would have canceled that drift. Each observation contributes one clipped estimate to a running average with one prior observation at zero. Change the adjustment by at most .8° per preparation, within ±1.5°. The original direct joint player continues to learn from its encoders and control its movement from current public information. Clearing the extra adjustment gives the original. Reversing it uses only that actor's own evidence, compensating for the adjustment previously applied.

The response model was trained on other simulated bodies and shots. The updated scalar can absorb stable bias from the camera, approach, paddle or arm. It need not equal a physical angle. Missing evidence provides no update. A new setup gets a fresh history. These actors already had bounce practice. No test on a physical arm or unseen skill here.

### Four new histories

Six drops and a hold per actor and setup. The actuator changes after two drops and returns after four. Static gain is unchanged. Each movement alters subsequent images and measurements. Use all 20 later drops for first arc measurements. The resting angle check is the simulated mount plus the three encoder offsets, assessed outside the control path. The actual outgoing speeds are simulation checks, unavailable to the learner. Compare mean absolute magnitudes in mm/s.

| Actor | Rest tilt | Observed first | Actual first | Actual second | Powers at 45 / 50 mm | Reach 1 / 2 / 3 | Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 1.188° | 53.4 | 55.6 | 100.4 | 36 / 34 | 23 / 10 / 3 | 1 |
| Learn | .545° | 35.7 | 36.7 | 66.5 | 36 / 33 | 22 / 13 / 1 | 2 |
| Reversed | 1.997° | 83.9 | 87.3 | 138.5 | 29 / 27 | 23 / 4 / 2 | 1 |

Tilt improved on 19 of 20 later attempts and in every setup on average. Observed first drift improved on 15. The last setup worsened from 16 to 19 mm/s. On 16 commonly observed second arcs the speeds were 101.8 / 63.7 / 142.6 mm/s. The physical simulation comparison includes all 20. Decreasing drift is an achievable consequence of learning.

The first scored power requires an upward paddle speed above 50 mm/s and rise at least 45 mm on physical contact two before expiry. Count consecutive powers. First offers earned 1 / 1 / 1 / 3 for everyone. The new learner scored 10 / 6 / 9 / 11 by setup against 9 / 8 / 8 / 11. It gained three powers on faster responses and lost three on slower ones. No fours. All twelve holds stayed inactive. Full measured rapid turns fell 34 to 31, issued rose 23 to 26. Worst travel over 16 held reads rose from 2.93° to 3.20°. No improvement in overall smoothness established. The [timing check](../cl1730_readiness_margin/README.md) erases the median difference. This is a calibration result, with insufficient evidence to change the player.

### Reproduction

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and its published fit. Start with this study's generated files absent.

```sh
for g in 0 1 2 3
do
  for mode in prior adapt reverse
  do
    .venv/bin/python -m scripts.continual.adaptive_level "$g" "$mode"
  done
  .venv/bin/python -m scripts.continual.adaptive_level_score "$g"
done
.venv/bin/python -m scripts.continual.adaptive_level_score
```

560.43 CPU seconds. Each check file includes independently reconstructed preparation observations under `proof[mode].updates`, the full actuator comparison, mask checks, physical measurements and score per attempt. All 6,300 readouts replayed. The shared tests also use the later CL1728 archives.
