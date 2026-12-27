# CL1735 · Learn to change timing within a movement

**The history that starts the movement matters.** On the same 24 simulated drops, shifting parts of the joint response cost two powers at the ordinary pose and added three with learned preparation. This led to the [fresh feedback check](../cl1736_coupled_timing/README.md). The broader changed-arm comparison failed its 50 mm requirement.

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/local_timing.py) · [Fit](fit.json) · [Results](results.json.gz) · [Tests](../../tests/test_local_timing.py)

Each decision gets an estimate of how late the arm responds from the joint commands and encoders during the current preparation. Compare the inferred response to the [prior based on table movements](../cl1704_ready_from_table/README.md). Keep the ordinary motor's ongoing encoder learning. Evaluate the same direct joint rates at the current estimated time to arrival and at a nearby time using **the current observations for both**. Blend continuously toward the earlier or later response by up to 1.5 reads. The learned timing changes with progress through the flight and the optical revision. The actual clocks, permissions, caps and revisions stay on their original schedule.

Practice used CL1680 and CL1684 with varied responses, paired perturbations of 30 weights and no gradients. Each candidate experienced its own motor updates. The budget was 16 rounds of 67 candidates, including the center, previous best and unchanged reference. Reward covered lift, extra height, repeat, support at ±10 ms, partial credit for close misses, displaced wins and motion cost. Every actor below uses the same single fit. An opening requires the second physical contact before expiry with upward paddle speed over 50 mm/s and at least 45 mm rise. Count consecutive qualifying contacts, also at 50 mm rise. The minimum sums each drop's worst score at 13 offsets from −10 through +10 ms.

| Fixed recordings | Drops | Original 45 / 50 | Learned 45 / 50 | Minimum 45 original → learned | Reverse signal | Startup signal | Pooled signs |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1693 unchanged | 24 | 28 / 25 | 29 / 29 | 27 → 25 | 27 | 28 | 28 |
| CL1693 changed | 96 | 101 / 100 | 103 / 99 | 92 → 94 | 97 | 105 | 102 |
| CL1730 original pose | 24 | 36 / 34 | 34 / 34 | 30 → 31 | 29 | 34 | 33 |
| CL1730 arc calibration | 24 | 36 / 33 | 39 / 38 | 30 → 35 | 32 | 34 | 33 |

On changed responses, five gains and three losses. Openings rose 78 → 83, pairs fell 22 → 19, first offers fell 20 → 19, rapid measured turns fell 43 → 29 and issued turns 46 → 27. A startup signal earned more powers. On calibrated reissues there were four gains and one loss. The minimum at 50 mm rose 29 → 34. Timing alone has insufficient evidence for promotion.

As in [CL1710](../cl1710_delay_readout/README.md), only development recordings are used and later camera observations stay fixed despite changed commands. Use the [CL1725 environment](../cl1725_preparation_effect/README.md). From the repo root with this study's generated outputs absent, run in order. Fit 46.32 CPU s, test 7.07.

```sh
.venv/bin/python -m scripts.continual.local_timing fit
.venv/bin/python -m scripts.continual.local_timing test
.venv/bin/python -m pytest -q tests/test_local_timing.py
```
