# CL1279 · Preserving energy under nearby changes

[Protocol](PROTOCOL.md) · [Search and replay](../../scripts/continual/tolerant_motion.py) · [Tests](../../tests/test_fast_impact.py) · [Results](results.json)

**Five movements achieved three consecutive powered contacts across all six search conditions. Only one retained that performance across four further changes.** These are privileged diagnostic trajectories from CL1272 camera starts. The player has no access to them during deployment.

| 16 weak starts, powered pair / triple | Original conditions | All six search variants | All four other variants |
|---|---:|---:|---:|
| Original commands | 11 / 0 | 5 / 0 | 3 / 0 |
| CL1278 optimized under one response | 13 / 12 | 3 / 0 | 3 / 0 |
| Pitch only, optimized across responses | 13 / 9 | 13 / 5 | 11 / 1 |

Optimize pitch references after preserving the first contact. Keep the original pan and roll, stop position, expiry and actuator bounds. The original and sharper elbow responses cross with restitution .665, .675 and .685. Score the mean and worst result equally. Reuse the CL1278 candidate as a seed, so the multi-condition test has additional practice. Challenge selected movements with the midpoint elbow, angle shifts ±.25 degrees, and restitution .67 or .68. Preserve the initial flex and change the normal and face offset consistently. The independent original actuator and contact simulation checked all 27 selected nominal histories against the fast implementation.

Among the 11 existing powered pairs, locking only the first contact retained every pair across training conditions and produced four triples. Locking the second contact as well retained those same pairs and produced two triples. Both reached one triple robust to the four changes. On 125330 the nominal search reached a powered fifth, which did not survive every tested variation. No repeatability or physical play claim.

On four of the five robust training triples with an original third contact, mean pitch commands at contact three were between −9 and +2 counts from preparation vs −26 to −18 previously. The fifth case had no original third. The arm often kept lifting into the next strike. This suggests learning how much movement to reserve while approaching the third contact. Require fresh camera-driven play and compare whether changes after the third still matter. Avoid copying trajectories. Run `python -m scripts.continual.tolerant_motion`. Worker CPU 149.38 s including reference checks.
