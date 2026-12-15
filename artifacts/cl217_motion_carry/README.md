# CL217 · Memory helps when early readings go missing

[Plan](PROTOCOL.md) · [Native trials](../../scripts/continual/motion_carry_trials.py) · [Player and evaluation](../../scripts/continual/motion_carry.py) · [Record](results.json) · [Single-stroke check](../../scripts/continual/prefix_check.py) · [Timing](timing.json)

Carry the last estimate across attempts, start acting on it immediately, and revise during the same stroke if the [four encoder changes](../cl216_first_motion/README.md) arrive. The original onset is always available. In the missing conditions, omit subsequent motion readings on alternate attempts starting with either the first or second. No missing values are imputed. The player sees readings only from its selected movement. Check a .75 → 1.25 → .75 schedule and its reverse in contiguous blocks of launches. The same 55 and 61 arrivals recur in each schedule and condition. Each branch starts at the historical posture and ends with its own return outcome.

| Set and missing readings | Carry legal / stable | Reset per shot | Reset per launch | Carry without current correction | Peak | Capped |
|---|---:|---:|---:|---:|---:|---:|
| Later, none | 59 / 49 | 60 / 49 | 59 / 48 | 62 / 49 | 52 / 40 | 46 / 36 |
| Later, first and alternate | 61 / 47 | 56 / 42 | 60 / 45 | 62 / 48 | 53 / 40 | 50 / 37 |
| Later, second and alternate | 59 / 50 | 52 / 39 | 58 / 47 | 64 / 52 | 52 / 41 | 45 / 36 |
| Rapid, none | 76 / 70 | 76 / 69 | 76 / 69 | 72 / 66 | 70 / 65 | 54 / 49 |
| Rapid, first and alternate | 73 / 68 | 63 / 56 | 72 / 68 | 73 / 68 | 60 / 55 | 56 / 49 |
| Rapid, second and alternate | 76 / 69 | 68 / 59 | 70 / 62 | 74 / 67 | 69 / 64 | 55 / 49 |

With missing data, carry gained/lost 8/3 and 11/4 later, 12/2 and 8/0 rapid vs resetting each shot. The net stayed positive after removing the most favorable launch in each comparison. **Across-launch benefit was weaker.** Removing one launch erased the advantage over launch reset in three of four missing conditions. Only the last row passed all gates. With complete readings there was no legal gain over resetting per shot. Stop the full-feedback extension.

Full-feedback carry scored 0 and 4 on the first attempts of six blocks, 14 and 22 in the first five of each block, and tied original on unchanged schedules at 30 and 38. Replaying just the first nominal input after either schedule produced the same fault later and same win rapid as per-shot reset with complete readings. With alternate missing readings it gained the later input in the second phase. This single repeated probe cannot establish retention. Writing only after wins or only after faults tied the full-feedback totals. On rapid with missing feedback, win-only got 70 and 74, fault-only 73 and 73. No replicated requirement for both. A successful scale estimate can still remove a useful error in a motion.

The 3,914 additional native branches and scoring cost 114.10 CPU seconds. Same-program branches exactly matched CL209, unadjusted starts reuse CL216. Recompute with `python -m scripts.continual.motion_carry` and `python -m scripts.continual.prefix_check`. Use motion_carry_trials to generate missing shards. The single-input implementation vectorizes 21 scale hypotheses. All 1,044 estimates matched batched inference to 1e−10. Warm inference alone took .257 ms median and .737 ms at the 99th percentile with one BLAS thread. Camera, motor, transport and hardware timing are excluded. The test is simulated and does not exercise an actual bus.
