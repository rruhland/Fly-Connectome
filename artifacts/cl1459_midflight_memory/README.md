# CL1459 · Let recent movements affect the next command

[Protocol](PROTOCOL.md) · [Additional control](FOLLOWUP.md) · [Controller](../../scripts/continual/midflight_memory.cjs) · [Launch](../../scripts/continual/midflight_memory.py) · [Verification](../../scripts/continual/midflight_memory_score.py) · [Results](results.json) · [Tests](../../tests/test_midflight_memory.py)

**All 64 per-drop scores matched the between-drop player.** The motion model could update during a strike. Replacing its current estimate with the starting estimate for just one decision at a time changed only 52 of 1,599 applied pitch commands. Better ability to predict a change in movement in [CL1453](../cl1453_signed_effect/README.md) did not yield more hits.

## What changes during each drop

Use the [CL1442](../cl1442_renew_motion/README.md) active simulation, rolling forward every issued command. After a receipt, estimate the joint movement caused by previous reference changes, observe the encoder increment, and update the eight-tap filter for each pitch joint by recursive least squares. Start a new displacement history at each activation, retaining learned coefficients and covariance within each installation. Both pitch readouts see the sum of the first three response weights on each joint at their next decision. There is no new learning threshold. This deliberately introduces one read of delay between receiving a measurement and using the new coefficients.

Keep the camera and calibrated pitch motor, including earlier bounce practice. The generic control changes only the initial mean, with the same table-derived covariance. This tests what the table-trained joint coefficients contribute. It cannot establish new-skill transfer without practice. The table and generic starts below update both during and between offers. The frozen and between baselines come from CL1442.

| Surface and profile | Hits | By setup | First drops | ≥1 / ≥2 / ≥3 / ≥4 | Before / changed / restored |
|---|---:|---|---|---|---|
| Livelier frozen | 39 | 5, 7, 14, 13 | 1, 3, 1, 2 | 20 / 11 / 7 / 1 | 16 / 10 / 13 |
| Livelier between | 41 | 5, 7, 14, 15 | 1, 3, 1, 2 | 21 / 13 / 7 / 0 | 15 / 14 / 12 |
| Livelier table | 41 | 5, 7, 14, 15 | 1, 3, 1, 2 | 21 / 13 / 7 / 0 | 15 / 14 / 12 |
| Livelier generic | 43 | 5, 7, 14, 17 | 1, 3, 1, 2 | 21 / 14 / 7 / 1 | 15 / 15 / 13 |
| Original frozen | 20 | 5, 2, 3, 10 | 1, 0, 0, 2 | 15 / 5 / 0 / 0 | 7 / 7 / 6 |
| Original between | 25 | 4, 2, 6, 13 | 1, 0, 0, 2 | 17 / 7 / 1 / 0 | 9 / 9 / 7 |
| Original table | 25 | 4, 2, 6, 13 | 1, 0, 0, 2 | 17 / 7 / 1 / 0 | 9 / 9 / 7 |
| Original generic | 24 | 5, 2, 6, 11 | 1, 0, 0, 2 | 18 / 6 / 0 / 0 | 9 / 8 / 7 |

The same 32 release seeds recur across rows. No hold activated and no drop missed activation. Score consecutive powered contacts starting at encounter two. Require paddle speed above 50 mm/s and rise ≥45 mm. Median one for both new players. On livelier surfaces generic won an extra hit on 142031 and 142035 in setup four. On the original surfaces the table mean displaced 142004 but retained a third powered hit on 142033 where generic earned only one. At 35 / 40 / 45 / 50 / 55 mm livelier scores were 41 / 41 / 41 / 40 / 40 table and 43 / 43 / 43 / 42 / 42 generic. Original scores were 30 / 29 / 25 / 22 / 20 and 30 / 27 / 24 / 21 / 17.

## How much of the learning reached the motor?

- On livelier surfaces 861 of 897 table-start inputs differed from their initial response in that activation. Withholding that update just for the current decision at identical observed history changed 24 commands. On original surfaces 666/702 inputs changed but just 28 commands. Generic had 33/915 and 28/693 command differences.
- Compared with updating between offers, first changed commands on the four initial livelier drops followed 11, 8, 17 and 12 active reads. On original drops they followed 9, 8, 6 and 7. All opening scores stayed fixed.
- Across matched 29.83 s on livelier surfaces issued rapid turns/s tied at 2.279 vs between and measured fell to .905 from 1.006. On original surfaces over 23.37 s, issued fell to 4.280 from 4.365 while measured rose to 1.284 from 1.241. Median measured travel over 133 ms after the commands fell from 1.411° to 1.373° and .578° to .509°. Issued jerk/speed rose from 576 to 581 and 671 to 686.
- Table vs generic on livelier surfaces gave 2.282 vs 1.611 issued, .906 vs .839 measured turns/s. On original surfaces 4.059 vs 4.015 issued, 1.103 vs 1.324 measured. There is no consistent advantage for the table mean. Keep CL1442 as a reference.

## Reproduction

Run `python -m scripts.continual.native_batch midflight_memory 0 1 2 3` and repeat for 4–7, 8–11 and 12–15. Run `python -m scripts.continual.midflight_memory_score cl1434 table` for each combination of cl1434 or cl1420 with table or generic, then with no arguments. Independent dense replay reissued the commands. A Python reconstruction checked the active response at each read, both pitch proposals and actual limits, then compared the persistent coefficients and covariance from the full numeric movement. Completed slots used 754.15 CPU seconds plus 162.82 for replay and scoring, excluding Node and repeat work.
