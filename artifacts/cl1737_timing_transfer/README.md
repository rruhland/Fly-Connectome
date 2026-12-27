# CL1737 · The timing benefit shrank on new setups

**Keep the original.** All five players had median one powered lift and failed two of four first attempts. The combined player saved one later opening, just as calibration alone did. Updating timing from each new preparation gave a single additional lift at the higher threshold. The [timing margin](../cl1741_timing_margin/README.md) and [matched release check](../cl1743_flight_factors/README.md) show why this is too weak to change play.

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/mixed_timing.py) · [Scoring](../../scripts/continual/mixed_timing_score.py) · [Results](results.json) · [Tests](../../tests/test_mixed_timing.py)

Keep the [CL1736](../cl1736_coupled_timing/README.md) players and fits. The additional control freezes only the timing channel at the first Ready movement. It still learns from encoders on every attempt and adjusts the next preparation from each observed arc. Compare four independent simulated histories with new camera and ball draws, changed position, age and mounting, and an added damped actuator response contributing 15–30% per pitch joint. The second mode varies by actuator. Each transient settles to the original gain. Both changes in each history occur without labels. These are stress cases within the existing camera and timing family. They are not identified dynamics of a real SO-101.

| Player | Powers 45 / 50 mm | Reach 1 / 2 / 3 | Initial / changed / restored | Full measured / issued rapid turns |
|---|---:|---:|---:|---:|
| Original | 26 / 25 | 19 / 6 / 1 | 8 / 8 / 10 | 20 / 19 |
| Calibration | 27 / 26 | 20 / 6 / 1 | 8 / 9 / 10 | 19 / 19 |
| Timing | 26 / 25 | 20 / 5 / 1 | 8 / 9 / 9 | 16 / 13 |
| Combined | 27 / 27 | 20 / 6 / 1 | 8 / 9 / 10 | 19 / 19 |
| Combined, first timing retained | 27 / 26 | 20 / 6 / 1 | 8 / 9 / 10 | 15 / 13 |

Score consecutive physical contacts from the second, paddle rising faster than 50 mm/s, lift at least 45 or 50 mm, before expiry. The original earned 7 / 4 / 8 / 7 by setup. Calibration, combined and first timing earned 7 / 4 / 8 / 8, all through 173731. Timing alone lost an existing second lift on 173733 in exchange for 173731. No fourth lifts. All 20 holds stayed inactive.

The combined timing signal's sign tracked the slower or faster response on 23/24 drops. The one exception was close to zero. Repeated estimation altered the movement without beating first timing on the main score. On later attempts, mean absolute tilt fell .705° → .560°, first physical drift 67.0 → 65.4 mm/s and second 98.5 → 94.5 mm/s. The original and combined players had shared measured speed 18.46 and 18.65°/s, jerk per speed 469 and 471 s⁻² and maximum post-stop travel 2.68° each. Two unstarted attempts stay in the score and are excluded from matched movement rates. The simpler first-timing control had fewer rapid turns.

**Where openings failed.** The first offers earned 1 / 0 / 1 / 0. On 173710 activation expired after four active reads. On 173712 and 173714 the wrist continuity check failed at the first clearance event. Marks remained visible. On the former, horizontal departure was about 1.87 radii, on the latter wrist stamps advanced by 96 ms. On 173728 paddle speed was about 4 mm/s despite a high rebound. All four failed for every player. See [the mechanical check](../cl1741_timing_margin/README.md). Hold and expiry rules are unchanged.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the existing CL1735 fit. From the repo root with generated CL1737 files absent, run the following. A naming collision with CL943 was corrected by moving the byte-identical simulation source and its pin paths, restoring CL943 and rerunning all scores. All rows, proofs and statistics matched the first pass. The retained run accounts for 789.88 CPU s. Including initial verification about 1,145 CPU s.

```sh
for g in 0 1 2 3
do
  for actor in prior adapt clock both start
  do
    .venv/bin/python -m scripts.continual.mixed_timing "$g" "$actor"
  done
  .venv/bin/python -m scripts.continual.mixed_timing_score "$g"
done
.venv/bin/python -m scripts.continual.mixed_timing_score
.venv/bin/python -m pytest -q tests/test_mixed_timing.py
```
