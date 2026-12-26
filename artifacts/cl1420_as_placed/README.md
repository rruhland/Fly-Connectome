# CL1420 · How much did learning after Ready contribute?

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/as_placed.py) · [Independent replay](../../scripts/continual/as_placed_score.py) · [Results](results.json)

**Learning the arm response between drops added five powered hits on four new simulated setups.** The first drop matched frozen exactly in every room. After it, adapting the response gave 21 vs 16 hits across 28 releases. Two rooms gained three each, one tied and one lost one. Grip shifted on drops 4–6 in rooms 0 and 2. Restitution changed on drops 3–5. Spin, hand drift, camera age, wrist placement and release height varied. Each room starts from the table-derived profile. The motor has earlier bounce practice. This isolates one type of continual learning.

| Start and response | Hits per room | First drops | Score ≥1 / ≥2 | Total at 35 / 40 / 45 / 50 / 55 mm |
|---|---|---|---|---|
| Wrist and online | 4,2,6,12 | 1,0,0,2 | 17 / 7 | 29 / 28 / 24 / 22 / 19 |
| Wrist and frozen | 5,2,3,9 | 1,0,0,2 | 15 / 4 | 24 / 21 / 19 / 17 / 14 |
| Zero and online | 4,1,7,11 | 0,0,0,2 | 17 / 6 | 27 / 26 / 23 / 19 / 15 |

Count consecutive encounters from the second at >50 mm/s upward paddle speed and ≥45 mm rise. All 32 releases triggered and all four holds remained inactive in each condition. No triples. Seven pairs in the first row include five in the last room. The median online score was one.

- **Joint memory.** Eight distinct response profiles in each room online, one frozen. Gained 142020, 142022, 142026, 142029, 142030 and 142033. Lost 142004. In the two rooms with grip changes, before / during / restored hits were 3 / 4 / 3 vs frozen 2 / 4 / 2. On fixed grips 6 / 4 / 4 vs 4 / 3 / 4. The benefit did not depend on reacting to a shifted grip.
- **Pose transfer.** Relative wrist changes alone leave the first grip ambiguous. A starting estimate from prior experience reduced opening error from 3.35° to 1.65° and improved one first drop. Gains on four releases displaced three vs zero. Initial errors of +1.91°, −2.11°, +.43° and +2.15° largely persisted. Absolute error in changing rooms was 1.15 / 1.18 / 1.15° on average. Four-measure optical matches covered six of eight recorded Desk 65 activations vs four frozen and two zero.
- **Motion.** Over 21.30 matched seconds measured rapid turns fell from 1.362 to 1.221/s with learning. Issued rapid turns rose from 3.850 to 3.944/s and measured jerk per speed from 540 to 551. Median measured travel over 133 ms after the last command fell from .914° to .800°. Against zero start, rapid turns rose both measured (1.353 vs 1.120/s) and issued (3.593 vs 2.939/s). No blanket smoothness or hardware claim.

Run `python -m scripts.continual.native_batch as_placed 0 1 2 3`, then slots 4–7 and 8–11. Run `python -m scripts.continual.as_placed_score vision` and repeat with frozen, zero and no argument. Generation 602.02 CPU s, replay and scoring 130.74 s.
