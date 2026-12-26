# CL1426 · Does the table player retain its skill after a bounce interruption?

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/pitch_interruption.py) · [Verification](../../scripts/continual/pitch_interruption_score.py) · [Results](results.json) · [Tests](../../tests/test_pitch_interruption.py)

**All four interruptions failed the retention screen.** The largest losses were on the first two games after the interruption. The unmodified player itself is sensitive to the numerical environment. These six reused development starts cannot estimate performance on new games.

Run two complete [CL641](../cl641_follow_games/README.md) games, both ending with two legal returns. Keep the online inverse motor model. Before the next six games, add all available movement examples from eight public bounce traces or continue uninterrupted. Keep the same table camera forecasting, direction choice, learned effect bank, recovery and direct joint readout. The regression learns to reproduce motor effects on successes and failures. This test uses recorded bounce practice followed by active table play. It cannot show acquisition in active bouncing.

| Insert before game three | Next six complete games | Total | Median | Immediate failures | Jerk / speed |
|---|---|---:|---:|---:|---:|
| None, concurrent control | 8, 8, 1, 4, 3, 1 | 25 | 3.5 | 0 | 1045 |
| Simulated, angular | 3, 1, 1, 1, 2, 2 | 10 | 1.5 | 0 | 1045 |
| Simulated, relative | 3, 2, 0, 4, 2, 2 | 13 | 2 | 1 | 1293 |
| Recorded, angular | 3, 1, 1, 1, 2, 2 | 10 | 1.5 | 0 | 1038 |
| Recorded, relative | 4, 1, 0, 3, 2, 1 | 11 | 1.5 | 1 | 1261 |

The screen required at least 20 per intervention, no extra zeros and a pooled median ≥3.5. Pooled median was two. The concurrent control had 24 replies and one opponent miss. A miss preserves the count through a serve. All 40 games ended with actual arm faults. All received public command reissue and independent native replay with checked events and placements. Actions, observations, requests and history matched exactly across the two pre-interruption games. Jerk divided by speed uses the CL909 per-game encoder measure in inverse seconds squared. Games diverge after the first changed command.

**Control correction.** The archived CL641 carry did not reproduce bit for bit, even in the initial games. The first observed command difference was about 3 × 10⁻¹⁵. Later outcomes changed. The old six-game suffix was 4, 1, 1, 2, 6, 2. We retained that comparison and reran the untouched player locally after detecting the mismatch. Only the local control met the exact prefix requirement. The difference between old and current runs limits causal claims about the size of the loss. No numerical cause has been isolated.

**Scope.** The [CL1420](../cl1420_as_placed/README.md) first room supplied 34,695 scalar training examples vs 7,755 from Desk 65 activations 51–58. Most overlap in time. Convert shoulder, elbow and wrist pitch to units of one native stride or .879° per unit. The latter multiplies information weight by about 32. Command and encoder origins are subtracted separately, which removes any initial tracking offset. Each receipt advances one model step regardless of elapsed time. A bounce step spans about twice the duration of a table step. The comparison confounds motor dynamics, sample rate, tracking offsets and dose. It rejects this direct merge. It leaves intact the possibility of learning a shared response in physical time.

Run `python -m scripts.continual.native_batch pitch_interruption 0 1 2 3`, repeat for slots 4 through 7, then `python -m scripts.continual.uninterrupted1426 0` and repeat with 1. Finish with `python -m scripts.continual.pitch_interruption_score`. Use the native environment and keep the public real-bouncing commit available locally. Final generation, replay and audit used 761.70 CPU seconds.
