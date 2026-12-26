# CL1522 · Which rebound laws fit the recorded drops?

[Protocol](PROTOCOL.md) · [Reader and calculation](../../scripts/continual/desk_energy.py) · [Per-contact residuals](results.json) · [Tests](../../tests/test_desk_energy.py)

**Keep weaker opening rebounds in development. The later response remains unresolved.** On all seven readable [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) approaches, a coefficient of .62 matched the images more closely than .84. Median best RMS errors were 2.12 and 9.27 mm. The absolute agreement check was weaker. Only four accepted .62, none .84, and two failed every tested value. Record 53 lacked a face mark in its first window. None of these numbers measures the actual material.

For the second visible low all eight windows were readable. Three admitted .84, and **every one of those also admitted .62**. The simulation check below failed the preregistered discrimination requirement. Keep .84 as a strong comparison, with weaker and changing responses in practice. [CL1517](../cl1517_contact_budget/README.md) showed considerable sensitivity to rebound **at the third contact**. These recordings cannot establish that response.

## How much error does each hypothesis require?

[CL1326](../cl1326_apparent_bounce/README.md) estimated free fall from a starting height. [CL1370](../cl1370_repeat_loss/README.md) compared that estimate to the next visible rebound. Here each candidate has to explain the ball's path on both sides of one low, without estimating release height. Use only public gaps in held ball radii, timestamps and encoder lift. At each of the first two confirmed lows take seven consecutive frame slots, three before and three after plus the minimum. A visible reversal may have another cause.

Convert gaps with a 20 mm radius. For time difference t in ms from the candidate collision, predict the gap in mm by

    clearance + lift_at_collision − lift_at_exposure
        + face_speed × t − .004905 t² + closing_speed × max(−t, coefficient × t)

Fit nonnegative closing speed in mm/ms and clearance from 18 to 34 mm by constrained least squares. Minimize RMS error independently for every coefficient over ±24 ms collision offsets, three exposure delays, host stamps or equal 33.28 ms spacing aligned at the low. [CL1514](../cl1514_setup_lesson/README.md) found evidence for equal spacing despite occasional long host intervals. Test five instantaneous face-speed offsets up to ±100 mm/s around the 66 ms encoder average. [CL1274](../cl1274_contact_motion/README.md) reported rigid-motion errors averaging 73–76 mm/s in simulation. This stress does not bound real error. The fitted speeds omit full blade orientation, spin, perspective, blur and uncertainty in the held scale.

The table counts compatible activations using CL1519 base residual tolerances of 2.39 mm at the first low and 2.10 mm at the second. Each coefficient gets its own best nuisance settings. Rows can overlap. A missing window and a window incompatible with every candidate are separate outcomes.

| Desk window | Readable | .50 | .565 | .62 | .69 | .75 | .84 | None of 13 tested |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First, stamped | 7 | 2 | 2 | 2 | 1 | 0 | 0 | 4 |
| First, equal | 7 | 4 | 5 | 4 | 3 | 0 | 0 | 2 |
| First, either clock + 5 mm tolerance | 7 | 7 | 7 | 7 | 6 | 5 | 1 | 0 |
| Second, stamped | 8 | 5 | 4 | 4 | 4 | 4 | 3 | 2 |
| Second, equal | 8 | 6 | 5 | 5 | 4 | 4 | 3 | 1 |
| Second, either clock + 5 mm tolerance | 8 | 8 | 8 | 8 | 7 | 6 | 5 | 0 |

## Can this distinguish known conditions?

On [CL1519](../cl1519_preload_play/PROTOCOL.md), withhold a whole installation at a time. Use the higher observed 90th percentile of best RMS errors for the true coefficient on the other three base installations as the tolerance. Apply the same tolerance to both players in the omitted installation. Count only readable windows with a corresponding simulator contact. The two players share launches. Truth enters scoring and tolerance calibration only.

| Player and low | Readable / 24 | True law accepted | True accepted and other rejected | Same decisive check with rigid speed |
|---|---:|---:|---:|---:|
| Base first | 22 | 16 | 15 | 17 |
| Learned first | 22 | 17 | 15 | 16 |
| Base second | 20 | 18 | 5 | 14 |
| Learned second | 22 | 21 | 9 | 18 |

The rigid check removes the instantaneous speed offsets and recalibrates its tolerance. At the second contact that assumption makes the same observations look much more informative. With offsets on known .62 second contacts, base accepted .62 but rejected .84 on just 1/14, learned on 4/16. In [CL1514](../cl1514_setup_lesson/active.json) with identical host delivery, the true .565 or .68 survived on 7/7 readable first windows with stamp-locked exposure and 6/7 uniform, then 5/5 each for second windows. No scored apparent low lacked the corresponding contact in simulation. These small repeated panels supply an empirical error comparison. They cannot validate the exposure age or camera model of the physical arm.

Run `python -m scripts.continual.desk_energy` with the generated results file absent and the pinned public Git object available. Then run `python -m pytest -q -p no:cacheprovider tests/test_desk_energy.py`. Single numerical thread, 1.06 CPU seconds including child reads and excluding tests and inspection. Eight tests passed. No new simulation, hardware access, player or release changes.
