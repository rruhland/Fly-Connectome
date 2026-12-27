# CL1672 · What a slower paddle normal changes

**Preserve the arm response needed for the next lift.** On the first powered contact, slower rotation reduced sensitivity to timing. The ball landed about as far from the edge. A few large gains depended on the motion the arm carried into the next hit, even after its commands had returned to the original sequence. The same strategy spoiled an existing reliable triple.

This is an offline mechanical intervention using known physical contacts and fixed past decisions. It cannot choose an action from available camera evidence. No altered command went to a player. [Protocol](PROTOCOL.md) · [Timing comparison](SCORING.md) · [Tighter control](TIGHT.md) · [Primary results](summary.json) · [Supplement](summary_tight.json).

## Realizable contrasts

Replay both [CL1671](../cl1671_drop_timing/README.md) histories on the same 24 releases. Each has 23 activations with two physical contacts before expiry. A third occurred on 19 flex and 17 carrier histories. Each set also contained four held controls, excluded. Edit one contact at a time. For each opportunity sample 20 batches of 96 movements using local perturbations and integer reachability back to the recorded position and rate. Preserve recorded activity, age, braking and axis limits. Select on agreement with the original physical contact and contrast in the RMS angular speed of the simulated face normal over ±20 ms. Use the actual substep durations. Require direct mutual agreement on lift, orientation, radius, time, height and command costs. The two selected speeds must differ by at least 5°/s. The original is a reference and need not have matching costs.

| History and physical contact | Pairs | Any qualifying motion ≤5°/s | Median RMS °/s | Powered totals across timings | Sum of minima |
|---|---:|---:|---:|---:|---:|
| Flex 1 | 21/23 | 16 | 10.4 / 3.3 / 11.7 | 1124 / 1013 / 1163 | 25 / 19 / 23 |
| Flex 2 | 23/23 | 1 | 23.7 / 17.9 / 39.1 | 1188 / 1335 / 1151 | 26 / 29 / 21 |
| Flex 3 | 17/19 | 5 | 40.5 / 26.6 / 46.2 | 996 / 984 / 997 | 23 / 22 / 23 |
| Carrier 1 | 21/23 | 16 | 10.4 / 2.9 / 11.7 | 1027 / 933 / 1010 | 25 / 20 / 24 |
| Carrier 2 | 23/23 | 1 | 26.0 / 19.7 / 38.4 | 1101 / 1201 / 1014 | 27 / 29 / 24 |
| Carrier 3 | 16/17 | 5 | 26.8 / 20.1 / 35.0 | 840 / 836 / 848 | 21 / 20 / 21 |

Triplets give original / slower / faster on admitted pairs. Stillness counts use the whole search before mutual pairing. These are feasible examples and search failures, with no optimality claim. Counts use consecutive powered contacts from physical contact two before recorded expiry. Sum each release's minimum over the 37 offsets separately. Timing points and histories sharing launches are dependent. The primary flex 2 score at recorded timing was 35 / 39 / 34. Worst over timing and six lag and recoil variants was 25 / 26 / 20. Measured rapid turns increased to 28 and 29 from 21. Slower rotation here need not make a smoother motion.

## What survives tighter matching?

For flex 2, primary median lift was 130 vs 139 mm/s on the slower and faster sides. Tightening the mutual tolerances to 1 mm/s, 0.05°, one integration tick and 1 mm for radius and height still admits all 23. Median RMS speeds were 21.7 vs 36.3°/s. Median rigid center speeds were 91 vs 175 mm/s, with vertical contributions from modeled flex of +49 vs −14 mm/s. These are separate medians. Effective lift includes local surface motion.

Of 851 native cells, 842 preserve the same prior launch across movements. On their 819 noncentral offsets the mean normal change from nominal fell from 0.381° to 0.214° and equivalent return displacement change from 2.84 to 2.16 mm. Mean next disk clearance was 27.60 vs 27.78 mm including outside crossings. Across all 851 offsets, 656 vs 672 land inside. Fewer angular deviations gave little extra radial protection.

Tight original / slower / faster powered totals were 1188 / 1238 / 1154, nominal 35 / 37 / 34, timing minima 26 / 26 / 21 and minima across six responses 25 / 23 / 19. Reducing the two flex gains 20% gave 1252 / 1209 / 1206. Increasing them gave 1184 / 1243 / 1095. Carrier had 22 tight pairs and native totals 1064 / 1120 / 982. These synthetic challenges can change the earlier flight. They do not bound a real actuator.

## Why the apparent advantage can reverse

[Retrospective breakdown](landing.json) shows 6 flex releases gained and 5 lost against the original under tight slowing. One gain exceeds the entire +50 total. For these neighboring releases, [exchange the flying ball](exchange.json) at the end of the rejoin write, when all three movements have identical ongoing commands. Copy position, velocity and spin from each donor at the same instant and timing offset. Every ball is over 30 mm clear after two contacts. Check each unmodified diagonal against the earlier results. Inspect the lift threshold alone at physical contact three.

| Release | Rejoin | Donor | Original arm | Slower arm | Faster arm |
|---|---:|---|---:|---:|---:|
| 166823 | 633 ms | Each of three | 0/37 | 37/37 | 0/37 |
| 166824 | 667 ms | Original | 37/37 | 19/37 | 37/37 |
| 166824 | 667 ms | Slower | 37/37 | 20/37 | 37/37 |
| 166824 | 667 ms | Faster | 37/37 | 15/37 | 36/37 |

On its own flight, 166823 gained 74 scores. Its slower third physical lift reached 76–119 mm/s instead of 3–20. It earned three scores at every timing and at least two under all six arm variants. Release 166824 lost 34 scores. Its original triple held across all six responses. Slowing reduced third lift from 70–89 to 33–51 mm/s despite at least 47 mm edge clearance. These deliberately selected cases isolate residual arm effects from changed ball flight. They cannot identify a unique cause within the arm. Test learning the next lift response conditional on recent commands, measured motion and time until the next encounter before imposing a general angular penalty.

## Reproduction

Use a fresh output directory with these three protocol files and original public inputs. Run the modules under scripts.continual in order with one core and the repository Python environment.

```
for name in normal_window_capture normal_window normal_window_audit normal_window_tight normal_window_score normal_window_landing normal_window_exchange
do
    python -m scripts.continual.$name
done
python -m scripts.continual.normal_window_score tight
python -m pytest -q tests/test_normal_window.py
```

About 220 CPU seconds for the analysis and tests, under 240 including inspections. Six tests passed. Compressed files contain the histories, selected edits and full timing arrays. Each includes provenance pins. Exchange rows index flight donor, columns arm, in the order above. The exchange field named powered tests the lift threshold alone. Timing and CPU fields can vary.
