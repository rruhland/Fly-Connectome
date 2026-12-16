# CL343 · Timing changes contact speed

[Protocol](PROTOCOL.md) · [Physical probe](../../scripts/continual/phase_drive_probe.py) · [Verification](../../scripts/continual/phase_drive_score.py) · [Results](results.json)

On 40 familiar CL310 states with both lateral goals, all archived frozen movements, contacts, landing sides and stability results reproduced. Each branch began at the original optical cue. Only the motor varied. These are conditional contacts on the ordinary table.

| Joint intervention | Hits | Legal | Requested half | Stable ±1 mm | Saves / losses | Median contact speed m/s | Face error ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 68 | 58 | 50 | 56 | — | 1.084 | 2.59 |
| One tick lag | 67 | 61 | 56 | 56 | 4 / 1 | 1.071 | 2.39 |
| Increase rate 35% | 70 | 59 | 52 | 48 | 3 / 2 | 1.226 | 2.90 |
| Both | 67 | 58 | 52 | 48 | 4 / 4 | 1.201 | 2.69 |
| Shift effort later | 69 | 59 | 54 | 55 | 3 / 2 | 1.147 | 2.24 |
| Shift effort earlier | 68 | 53 | 47 | 47 | 1 / 6 | .973 | 2.43 |

Face error compares the physical paddle normal to the desired impulse at separation. CL342 measured the direction of actual ball velocity change, which can differ from the paddle normal. On the 68 contacts common to both effort shifts, later minus earlier produced a median +.268 m/s in surface normal speed, −.17° face error, −2.30 mm distance from center and +.125 ticks in timing. Limiting the per-axis change ensured the same reference at the rounded contact deadline. Achieved position and timing still change.

The joint lag and rate intervention failed. Stop that combination. The signed shift passed the criterion for testing learned feedback. Its net gain of one over original and loss of one stable outcome offer little support for applying it indiscriminately. The one-tick lag is a useful simple control. No learned improvement here.

Independent Sol 6.2 high reviewer effect_review identified low achieved speed on six CL340 short returns and suggested a matched early and late redistribution. Primary implemented and verified the comparison. First run stopped on a missing contact flag and was corrected to read the same contact column as CL310. 1,176 native branches, 123.13 worker CPU seconds on completed runs. Use CL161 settings, `python -m scripts.continual.native_batch phase_drive_probe 0 1 2 3`, then `python -m scripts.continual.phase_drive_score`.
