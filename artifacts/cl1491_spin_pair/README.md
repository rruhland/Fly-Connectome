# CL1491 · Same observed drop, opposite rebound

[Protocol](PROTOCOL.md) · [Launch intervention](../../scripts/continual/spin_pair.py) · [Scoring and comparison](../../scripts/continual/spin_pair_score.py) · [Results](results.json) · [Paired records](comparison.json) · [Tests](../../tests/test_impact_frame.py)

**None of the four first drops scored a powered hit under both signs with any of the three controllers.** For each [CL1490](../cl1490_same_handle/README.md) launch reverse only initial spin about x and let physics evolve. Leave release velocity, other spin components, motion limits, estimate and camera settings fixed. Compare public processed observations, joint readings and issued commands before first contact. All 12 first-drop comparisons matched exactly. Earlier experiences can already differ on the second drop. These are correlated interventions on practiced development players.

| Angle estimate | Four pairs with flipped spin | Hits original → flipped | First + second flipped | Drops scoring under both signs |
|---|---|---:|---:|---:|
| Wrist | 0/2, 1/0, 0/0, 1/1 | 5 → 5 | 2 + 3 | 0/8 |
| Table median | 0/2, 3/0, 0/0, 1/1 | 5 → 7 | 4 + 3 | 0/8 |
| Reversed table | 0/1, 1/0, 0/0, 1/0 | 9 → 3 | 2 + 1 | 1/8 |

On seed 142001 the reversed estimate went from four hits to zero. Speed along the shaft after first contact changed from −.017 to +.442 m/s. Initial contact occurred at 202 ms. The first difference in processed observations appeared at control tick eight and the commands diverged at ten. With the correct table estimate the corresponding outgoing velocities were −.191 and +.269 m/s, hits one and zero. The mean absolute change in outgoing shaft velocity for table was .403 m/s over eight pairs. These velocities and the spin intervention are evaluator evidence only.

Use the [shared scoring and audit](../cl1489_pitch_bridge/README.md). All drops activated. Table gained two hits over wrist at the 45 mm criterion with no displaced hit. Removing the best setup left zero gain. At 35, 40, 45, 50 and 55 mm table scored 8, 7, 7, 7, 6. Wrist scored five throughout. Over 4.733 shared seconds measured turns / rapid turns / mean jerk per speed were 57 / 0 / 553 wrist, 59 / 0 / 528 table and 59 / 1 / 581 reversed. No player change. This establishes ambiguity for the current processed observations. It does not establish how much spin the user imparts or what an actual camera can resolve.

Test whether one common opening can keep both rebounds reachable until public observations diverge. Check small changes in release and camera delays before investing in a new learning rule. Include unspun and lower-energy controls. Preserve existing permissions and stopping logic.

Regenerate after CL1490 in a disposable checkout without this study's generated files. Use one numerical thread per job. CPU 184.98 s for play and scoring, 6.15 s for the final comparison and 30.30 s for its earlier run. The [publication step](../../scripts/continual/portable_trial_pins.py) verifies dependencies before converting absolute source paths and updating dependent metadata hashes. We reissued the comparison after converting CL1490 metadata and verified identical results. The final publisher processes all dependencies together. [Tests](../../tests/test_portable_trial_pins.py) cover damaged inputs, nested references and reruns.

```sh
python -m scripts.continual.native_batch spin_pair 0 1 2 3
python -m scripts.continual.spin_pair_score score
python -m scripts.continual.spin_pair_score
python -m scripts.continual.portable_trial_pins
```
