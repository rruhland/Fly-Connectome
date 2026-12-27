# CL1739 · Training for lift across the paddle lost a third hit

**Keep the original motor.** On 24 drift-calibrated releases, the learned feedback improved the timing minimum from 30 powers to 34. Training on speed at the actual impact reached 35. Both lost the same nominal triple. On 96 changed-arm reissues the disk learner earned 99 nominal powers against 101 unchanged and 100 with actual-point training. It added eight rapid measured turns. Erasing the additional response term preserved more powers.

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/patch_speed.py) · [Fit](fit.json) · [Evaluation](../../scripts/continual/patch_speed_score.py) · [Results](results.json.gz) · [Position check](POSITION.md) · [Position code](../../scripts/continual/patch_speed_position.py) · [Position results](position.json.gz) · [Tests](../../tests/test_patch_speed.py)

## Motor and practice

[CL1734](../cl1734_level_exchange/README.md) showed that a ball can move closer to center and lose a lift because rotation contributes less speed there. Try learning the joint feedback that leaves enough normal speed anywhere within 50 mm of center. At each actual impact the grader computes the speed on the central axis at the same normal separation. It subtracts the radius times the magnitude of the in-plane change in normal per second. This gives the lowest speed across that disk at the same instant. A new impact elsewhere might occur at a different time, with different incoming motion.

The two direct corrections use the same three inputs at each pitch joint. The public motor already estimates joint motion from issued targets and encoder changes. Use its current estimate of the response over three reads, the preceding issued rate and latest measured rate. The fit learns a common gain and a difference proportional to nominal joint leverage for each input. One set applies before the optical revision, then one of two sets based on the current rebound estimate. The existing rate limits, vision-age braking and stops remain in force. A total of 18 fitted coefficients, no additional phase shift, planning or backpropagation. The controller has prior bounce experience.

Practice used 48 archived launches from CL1680 and CL1684, each with two simulated actuator orders. 92 of 96 were active. Both fits used 14 rounds with the same sequence of random perturbations, evaluating the original, incumbent, center and 44 perturbations per round. Grade powers, margin, motion and extra speed at the actual point or across the disk. The impact measurements are available only to the grader. Both fits gained five nominal powers and lost one, 109 → 113. Both improved the count also clearing the disk speed requirement from 105 to 109. One recording ended during valid tracking. The first run stopped at the final-write check. The repeated fits rejected one candidate in each of the first two rounds per fit on the four-count final bound. All subsequent selected movements met it.

## Transfer on repeated films

The 96 changed-arm cases use CL1693's 24 simulated releases with four other actuator assignments each. The 24 calibrated cases use [CL1730](../cl1730_readiness_margin/README.md) with the drift correction. Preserve camera tracks, stopping evidence, pan and roll. Each actor gets the encoders produced by its own commands. It can adapt during the movement and across attempts. These simulations reuse camera and Ready histories from the earlier runs. They do not test how changed movement alters the next image, calibration or grant.

Count consecutive lifts from contact two, upward speed over 50 mm/s, pre-expiry contact and rise at least 45 or 50 mm. The time minimum takes each release's lowest count over 13 offsets at 600 Hz within ±10 ms. A separate [post hoc test](POSITION.md) added y shifts of ±8 mm at each time, giving 39 grades per movement. Each cell gives 45 / 50 mm counts. Reach counts are nominal at 45 mm. No four or eight in these comparisons.

| Panel and motor | Nominal | Reach 1 / 2 / 3 | Time minimum | Time and position minimum |
|---|---:|---:|---:|---:|
| Changed arms, original | 101 / 100 | 78 / 22 / 1 | 92 / 91 | 88 / 85 |
| Actual point | 100 / 98 | 79 / 20 / 1 | 93 / 89 | 88 / 84 |
| Disk | 99 / 98 | 79 / 20 / 0 | 92 / 89 | 88 / 84 |
| Disk, erase response gain | 104 / 101 | 81 / 22 / 1 | 95 / 93 | 89 / 86 |
| Calibrated, original | 36 / 33 | 22 / 13 / 1 | 30 / 29 | 30 / 28 |
| Actual point | 35 / 34 | 22 / 13 / 0 | 35 / 32 | 33 / 32 |
| Disk | 35 / 33 | 22 / 13 / 0 | 34 / 32 | 33 / 32 |
| Disk, erase response gain | 36 / 33 | 22 / 13 / 1 | 35 / 33 | 33 / 31 |

**The disk bonus did not improve placement tolerance over the matched fit.** On the calibrated releases the extra speed test across timing gave 23 original powers and 32 for the disk learner. Actual placement shifts retained 30 and 33. Two matched examples explain much of the improvement. Both fits recovered two robust powers each on 172612 and 172624. On 172624 nominal speed at the first scored lift rose from 56.9 to 74.5 mm/s with disk training and to 72.0 with actual-point training. Both lost the original robust third lift on 172628.

On **172628**, the first scored contact improved from 74.4 to 107.9 mm/s with disk training. But by the third lift, contact had moved from 48 to 63 mm off center. Local speed fell from 75.6 to 27.7 mm/s even though rise was 56.9 mm. Center speed fell from 111.4 to 65.9 mm/s. Even the original first lift narrowly cleared the disk test at nominal timing and failed it at some offsets, yet all three powers survived every tested time and placement on that movement. This diagnostic can penalize good recoveries. Train on consequences of actual placement changes, protecting later speed and held travel as well as the opening.

## Which feedback mattered?

The erasure removes just the added gain on the learned response. The original observer and the corrections on last command and encoder change remain. Reversal changes the sign of that added gain. Reset starts the whole pitch observer over before each offer. Fixed holds the observer at its initial estimate. All controls use the same recorded optical evidence. Reset matched each corresponding updating motor on its first offers.

| Nominal 45 mm | Original CL1693 | Changed CL1693 | CL1730 original preparation | CL1730 calibrated |
|---|---:|---:|---:|---:|
| Original updating | 28 | 101 | 36 | 36 |
| Original reset | 25 | 104 | 34 | 34 |
| Original fixed | 23 | 96 | 30 | 32 |
| Actual point | 26 | 100 | 33 | 35 |
| Disk | 26 | 99 | 33 | 35 |
| Erase | 26 | 104 | 36 | 36 |
| Reverse | 27 | 102 | 34 | 36 |
| Disk reset | 24 | 101 | 33 | 36 |
| Disk fixed | 23 | 99 | 33 | 38 |

- On changed arms the disk motor gained three powers and lost five, including one opening on 169322. Setup differences were 0 / +2 / −2 / −2. First offers across 16 histories totaled 20 original, 18 point and 19 disk. Totals by pair of attempts before the actuator change, after it and on restoration were 32 / 28 / 41 original and 31 / 28 / 40 disk. Nominal and timing medians were one for both. Erasure gained four powers in one setup and lost one elsewhere.
- On calibrated launches the unchanged first offers earned 1 / 1 / 1 / 3 and both fits earned 1 / 1 / 1 / 2. Every later nominal count matched the original. Timing differences for the disk motor were +1 / +2 / +2 / −1. Its timing median went from one to 1.5 against two for point training. Nominal medians were two. Erasure preserved every nominal count. Both extra nominal powers from freezing compared with unchanged came from setup two on net.
- On original CL1693, both fits and erasure lost openings on 169315 and 169319. The latter was a first offer. The evidence favors neither the added response correction nor blanket freezing. Do not promote an ablation from this screen.

## Five-axis motion

Compare matched active intervals within each replay, including the next measured sample after each issued command. Speeds in degrees/s and jerk divided by speed in s⁻² are averages across drops. Rapid turns are totals. Held travel in degrees is the measured path over the next 15 intervals, padding held targets where needed. The windows here follow each original recording's active duration, which can differ from the intersection in CL1730.

| Panel and motor | Issued / measured speed | Issued / measured jerk per speed | Rapid issued / measured | Median / peak held travel |
|---|---:|---:|---:|---:|
| Changed, original | 25.9 / 20.2 | 518 / 453 | 70 / 47 | .40 / 2.30 |
| Point | 25.5 / 19.8 | 516 / 455 | 71 / 61 | .49 / 2.43 |
| Disk | 25.5 / 19.9 | 514 / 451 | 70 / 55 | .56 / 2.41 |
| Erase | 25.4 / 19.9 | 516 / 451 | 71 / 59 | .42 / 2.41 |
| Calibrated, original | 24.0 / 19.1 | 533 / 470 | 26 / 31 | .13 / 3.20 |
| Point | 23.6 / 18.7 | 535 / 472 | 23 / 29 | .14 / 3.19 |
| Disk | 23.8 / 18.9 | 534 / 467 | 23 / 25 | .19 / 3.21 |
| Erase | 23.8 / 18.8 | 532 / 466 | 26 / 27 | .23 / 3.24 |

### Reproduction

Use the CL1730 environment with one numerical thread and prior archives available. Start with this study's generated files absent. Every unchanged movement and phase score matched CL1735. On original arms, native contacts agreed within 1e−7. The independent joint response calculation matched measured pitch trajectories within 1e−8 degrees.

```sh
.venv/bin/python -m scripts.continual.patch_speed
.venv/bin/python -m scripts.continual.patch_speed_score
.venv/bin/python -m scripts.continual.patch_speed_position
.venv/bin/python -m pytest -q tests/test_patch_speed.py
```

Recorded CPU seconds were 68.57 for both practice fits, 12.23 for the screen and 5.34 for the position check. Initial constraint stop used 6.27. Allow 104 CPU seconds overall including tests, serialization and inspection. No hardware measurements, new permissions or deployment changes.
