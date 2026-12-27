# CL1730 · The extra pairs were sensitive to timing and height

**The higher median did not survive a 10 ms timing test.** Both ways of learning alignment got nine pairs across the full timing range against eight for the reference. Only the learner using drift kept that one extra pair with the stricter rise requirement too. Total powers for this learner tied or fell. Keep the original.

![Resting pitch across six drops and number of pairs at four thresholds](alignment.svg)

[Protocol](PROTOCOL.md) · [Reconstruction](../../scripts/continual/readiness_margin.py) · [Actuator](../../scripts/continual/readiness_margin.cjs) · [Chart](../../scripts/continual/readiness_margin_plot.py) · [Data](results.json.gz) · [Tests](../../tests/test_readiness_margin.py)

Take all 120 issued movements from [CL1726](../cl1726_adaptive_level/README.md) and [CL1728](../cl1728_grip_control/README.md), including their actuator switches and recovery from the previous movement. Reproduce every measured trajectory within 1e−8 degrees. All nominal contacts agreed within 9e−14 in native units. Check every 600 Hz increment of ball release phase across ±10 ms while preserving the commands, stop and camera history. Take the minimum for each attempt. The actor does not see different frames in these extra physical grades. This stress test is separate from the primary coupled simulations.

| Preparation | Nominal 45 mm | Minimum 45 mm | Minimum 50 mm | Reached 1 / 2 / 3 across offsets at 45 mm |
|---|---:|---:|---:|---:|
| Original | 36 | 30 | 30 | 20 / 8 / 2 |
| Learn from drift | 36 | 30 | 29 | 20 / 9 / 1 |
| Reverse drift | 29 | 23 | 23 | 18 / 4 / 1 |
| Learn from gravity | 35 | 31 | 29 | 20 / 9 / 2 |
| Reverse gravity | 30 | 25 | 24 | 19 / 5 / 1 |

The drift learner gained nominal pairs on 172603 and 172633 by raising 41 mm rebounds just past 45 mm. Neither new pair cleared 50 mm. On 172624 it recovered an edge exit, with a pair at 50 mm. One tested timing then lost the opening. **None of these three new pairs survived the entire timing range.** A different drop accounted for the advantage at the margin.

## Which lifts were displaced?

At nominal timing extend the face only to diagnose the first missed crossing. The effective radius is 76 mm. Counted powers need upward speed over 50 mm/s and rise at least 45 mm before expiry.

| Seed | Original → drift / gravity | First lost power |
|---|---:|---|
| 172611 | 1 → 0 / 0 | Rise only 43.2 / 43.5 mm. Both crossed near the middle. |
| 172614 | 3 → 2 / 3 | Drift got 48.8 mm/s with 62.8 mm of rise. |
| 172630 | 3 → 2 / 1 | Drift crossed 101 mm from center. Gravity missed the previous contact at 81 mm. |

Across the 24 releases, the reference stopped with 18 lows, nine slow crossings and seven outside the face, with overlaps. The drift learner had 16 / 10 / 7, gravity 16 / 9 / 8. No first failure was late. Merely improving the static angle leaves the vertical launch and remaining speed for the *following* return unresolved.

## Matched five-joint motion

Intersect active reads across all five actors for each release, totaling 21.3 seconds per actor. Speed and jerk per speed are averages over drops. Rapid reversals sum across all joints. Peak travel after stopping uses 16 held readings, extending in simulation when needed. Travel can accumulate across several axes.

| Preparation | Measured speed °/s | Measured / issued jerk per speed, s⁻² | Rapid measured / issued | Peak travel after stop |
|---|---:|---:|---:|---:|
| Original | 19.79 | 478 / 539 | 28 / 22 | 2.93° |
| Learn from drift | 19.84 | 481 / 541 | 24 / 24 | 3.20° |
| Reverse drift | 19.66 | 472 / 527 | 26 / 19 | 1.94° |
| Learn from gravity | 19.89 | 471 / 530 | 27 / 25 | 3.04° |
| Reverse gravity | 19.67 | 474 / 532 | 26 / 18 | 2.79° |

These changes mix gains and losses. The simulation cannot establish how a taped paddle would oscillate after movement.

### Reproduction

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) with the preceding archives and Matplotlib. Begin with this study's generated archive absent.

```sh
.venv/bin/python -m scripts.continual.readiness_margin
.venv/bin/python -m scripts.continual.readiness_margin_plot
.venv/bin/python -m pytest -q tests/test_readiness_margin.py
```

84.50 CPU seconds for reconstruction and grading.
