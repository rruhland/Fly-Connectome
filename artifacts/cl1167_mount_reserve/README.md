# CL1167 · Correct more of the observed grip before the next drop

[Protocol](PROTOCOL.md) · [Ready](../../scripts/continual/mount_reserve.cjs) · [Simulation](../../scripts/continual/mount_reserve.py) · [Replay](../../scripts/continual/mount_reserve_score.py) · [Results](results.json) · [Tests](../../tests/test_short_margin.py)

The [CL1164](../cl1164_short_margin/README.md) reference could estimate a six-degree mounting error and correct at most 4.75° at Ready. Here the three pitch joints can use 26 counts each, up to 6.86° together. This retains at least one full eight-count increment in each direction. The same previous command, 45-count recovery distance, 30 preparation exchanges, two-count preparation speed, joint limits and clearance rules apply. Verified every recovery by independent enumeration. Compared the existing grip learner alone and with an additional correction from the latest incoming velocity. Both matched the original cold traces exactly. No physical range change.

| 32 releases | Wide reference | Grip | Grip plus last velocity |
|---|---:|---:|---:|
| Used extra range | 0 | 21 | 28 |
| Mean absolute lateral speed after opening, mm/s | 121 | 77 | 70 |
| Reached second contact | 24 | 31 | 31 |
| Powered second | 12 | 16 | 15 |
| Powered pairs | 2 | 4 | 1 |
| Total powered hits | 14 | 22 | 16 |
| Median / best run | 0 / 2 | 0.5 / 4 | 0 / 2 |
| Edge exits | 20 | 11 | 13 |

**Where grip helped.** On the steepest setup, second contacts went from two to eight, powered seconds from two to five and powered hits from two to eight. Hit gains across setups were +2, +6, 0 and 0. It retained every original powered second and pair. Added second lifts on 116406, 116412, 116413 and 116416. On 116417 it extended one to four. [CL1168](../cl1168_desk_neighbors/README.md) checks which gains resemble the published recordings. [CL1169](../cl1169_grip_learning/README.md) removes individual updates.

**Limits.** All gains came on .62 and .77. All 16 weaker releases reached a second contact, only one earned a powered hit. Matched rapid turns rose from 1.64 to 1.82/s (36 to 40 in 21.97 s, +11.1%), exceeding the 10% limit. Measured jerk per speed rose from 694 to 753. All started 32, kept four held trials inactive, had the same two preparation flags and 1.12 mm peak travel. The first offers remained unchanged. The additional release correction reduced lateral speed slightly more but cost six hits vs grip. Retain grip as a research candidate only.

Run `python -m scripts.continual.native_batch mount_reserve 0 1 2 3` then `python -m scripts.continual.mount_reserve_score`. Generation 319.68 and verification 91.40 Python CPU seconds.
