# CL1457 · The first brake permits changes in both directions on different joints

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/early_room.py) · [Results](results.json) · [Tests](../../tests/test_early_room.py)

**At the first brake, 27/32 starts on each panel allowed at least one joint to change in each direction for a one-count request. None allowed both full three-joint steps.** This explains why the timing of a correction matters. The powered upside of a single edit remained small.

Use [CL1439](../cl1439_spin_ambiguity/README.md) physical branches with fixed public observation histories. Change one bounded pitch request. Then the original direct motor consumes the resulting joint references, recomputing later increments. The unedited branch recovered all applied commands exactly and each contact within 1e−7. The first brake is the first pre-revision request opposing some previous velocity in the dot product of step change and previous step. Rollover starts at the end of the first revised forecast. Every opportunity is selected with public inputs only. The hindsight columns use outcomes.

| Panel and event | Times | Any axis each sign ±1 | All axes both signs ±1 | Hits at 0, −1, +1, −2, +2, −4, +4 | Per-drop best |
|---|---:|---:|---:|---|---:|
| Livelier opening | 32 | 4 | 0 | 33, 34, 33, 32, 33, 31, 33 | 34 |
| Brake | 32 | 27 | 0 | 33, 35, 34, 33, 34, 33, 33 | 35 |
| Revision | 31 | 8 | 1 | 33, 34, 34, 34, 34, 34, 36 | 36 |
| Rollover | 31 | 21 | 2 | 33, 34, 32, 34, 32, 32, 28 | 35 |
| Original opening | 32 | 6 | 0 | 24, 25, 24, 24, 24, 24, 24 | 25 |
| Brake | 32 | 27 | 0 | 24, 24, 24, 24, 24, 23, 21 | 25 |
| Revision | 31 | 16 | 6 | 24, 24, 24, 24, 23, 23, 23 | 24 |
| Rollover | 31 | 27 | 2 | 24, 23, 24, 23, 25, 23, 25 | 25 |

Three gains at the livelier revision were all from setup four. The same +4 displaced one on the original surface. A −1 brake rescued two livelier third powered hits, none on the original surface. The counts reflect a specific archived motor. They do not bound other policies. Try using measured recent error where the needed joint direction is still available, with all failures retained.

Run `python -m scripts.continual.early_room`. Two equivalent scoring runs took 1.67 and 2.32 CPU seconds. The second added support for different per-axis changes in [CL1462](../cl1462_brake_feedback/README.md) with identical measurements.
