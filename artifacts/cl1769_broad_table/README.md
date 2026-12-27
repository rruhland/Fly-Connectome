# CL1769 · Learning when each joint moves restored old returns

**Keep the original player.** With different command delays on the five axes, comparing encoder travel directly with issued movement recovered seven net returns on one schedule and nine on a second. A model fitted to ordinary strokes recovered only one and three. Resetting timing memory at each launch matched every legal and three-height award of the direct comparison. The arm made more rapid turns. The direct comparison produced no new win over the same movement without delays on either schedule.

[Plan](PROTOCOL.md) · [Controller](../../scripts/continual/broad_table.py) · [Native tests](../../scripts/continual/broad_table_native.py) · [Primary results](results.json) · [Challenge](CHALLENGE.md) · [Controls](checks.json) · [Retention](retention.json) · [Tests](../../tests/test_broad_table.py) · [Hashes](files.sha256)

## What the arm could learn

Unlike the occasional forecast changes in [CL1763](../cl1763_proposal_calibration/README.md), all 228 approaches supplied evidence. The arm began moving on the first inward camera packet with [CL1609](../cl1609_split_pace/README.md)'s fixed preparation learned from 159 CL909 follow-ups. The [CL908](../cl908_intercept_memory/README.md) assisted motor and cue remained in use. At the cue, the controller compared up to eight completed encoder intervals with four possible delivery ages of its own requests. It retained four probabilities per joint across approaches and launches. It shortened the remaining movement time separately on each joint by the most probable age, maintaining the existing blend, terminal rates, .8 command bound and fourth-read optical revision. No native state, assigned delay, future cue, action search or backpropagation enters this decision.

The original hypothesis was that a fitted inverse would recover the commanded displacement from encoder movement more accurately. Practice included 1,464 intervals across 183 CL909 requests. Pan and roll travel correlated at −.991. When estimating pan, the learned coefficient on pan travel was .070 and on roll travel −.917. In practice this fit reduced mean absolute pan displacement error from 17.24 to 9.33 mrad. In the first evaluation it increased error from 1.56 to 11.49 mrad. With the other schedule it increased error from 1.40 to 15.66 mrad. Fitting each axis separately reduced the last error to 7.49 mrad. The approach also moves differently from the practice stroke. These comparisons do not isolate one cause.

![Correctly inferred joint delays and return scores](joints.svg)

## Native outcomes

The two schedules use the identical historical 228 follow-ups from 48 CL914 and CL1102 launches. In the first, six launches per panel had ordinary delivery, the next twelve had joint-specific delays of zero through three reads, then six returned to ordinary delivery. In the second, delays moved between joints every six launches within each panel while averaging 1.2 reads. These are simulated command queues initialized at the first inward reading. No actuator settings changed.

Each cell gives legal returns and returns legal at the same initial height and both ±1 mm. This stability measure does not cover intermediate heights or other disturbances. Controls for direct travel and the second schedule were defined after observing the primary results.

| Timing rule | First schedule / 228 | Second schedule / 228 |
|---|---:|---:|
| No adjustment | 175 / 159 | 174 / 153 |
| Always one read | 180 / 168 | 181 / 167 |
| Always two reads | 179 / 167 | 181 / 170 |
| Fitted inverse, all joints | 176 / 162 | 177 / 158 |
| Fitted separately | 180 / 167 | 182 / 166 |
| Direct travel with updates | **182 / 168** | **183 / 168** |
| Current approach alone | 181 / 165 | 183 / 168 |
| Reset at each launch | 182 / 168 | 183 / 168 |
| Previous approaches alone | 182 / 168 | 183 / 168 |
| Common age from all joints | 179 / 166 | 181 / 167 |
| Rotate chosen ages by two joints | 178 / 168 | 180 / 167 |
| Exact ages, evaluator only | 182 / 168 | 183 / 168 |

- **Primary test failed.** On the first schedule's 113 delayed approaches the fitted inverse got no complete age vector correct. It saved two returns and displaced one against no adjustment. Pooling the fitted evidence across joints matched its 85 legal and 74 stable. Resetting the fitted timing memory also matched its totals.
- **Within an approach.** Direct travel identified all five ages together on 218/228 on each schedule and matched every exact-age legal and stable award. Against no adjustment it gained seven and lost zero, then gained ten and lost one. Dropping the strongest launch's contribution left +4 and +7 on those recorded decisions. Each constant lost two nominal returns to direct travel on the second schedule, but advancing two reads won two more stable returns. Neither timing screen passed.
- **Across approaches.** Carrying direct evidence changed 91 movements on the first schedule relative to the current approach alone. It saved only 10835 leg two at nominal height and displaced none. Omitting that launch removed the gain. On the second schedule 83 changes left every legal and stable award unchanged. The first follow-up of each launch scored 40/48 on both schedules with direct travel and with reset. On the first five approaches of each delivery period direct travel earned 21/30 then 27/35, matched by current evidence alone and reset. All three won 73 of 85 after ordinary delivery resumed.
- **Earlier wins.** A [separate audit](RETENTION.md) compared with the ordinary CL1609 motion delivered without any delay on all 228. This control earned 183 legal and 168 stable. Direct travel lost 13998 leg two on schedule one and matched every nominal award on schedule two. It reproduced the same 168 stable wins on each schedule.

## Motion and checks

Measure through the last shared encoder sample for all variants on each approach. Count sign reversals with adjacent increments above .001 in magnitude and rapid repeats within three reads. Variation sums absolute changes in measured joint velocity across the five axes per approach. [Checks](checks.json) include each axis separately. There were no rapid issued turns. No post-recovery or stop evidence is available.

| Schedule and rule | Contacts | Measured rapid turns | Variation, rad/s | RMS rad/s | RMS jerk / speed, s⁻² |
|---|---:|---:|---:|---:|---:|
| First, no adjustment | 198 | 176 | 21.52 | .914 | 518 |
| First, direct travel | 199 | 203 | 22.06 | .923 | 532 |
| Second, no adjustment | 200 | 172 | 21.05 | .911 | 511 |
| Second, direct travel | 200 | 194 | 22.50 | .927 | 528 |

Each new motion used native grading and independent command replay. The ordinary commands, available nominal encoders, contacts and awards matched CL1609. Within each branch the observed preparation was identical up to the cue. The primary [archive](trials.json.gz) contains 1,145 candidate motions and 2,913 nominal and shifted grades excluding reference checks. The [challenge](challenge.json.gz) added 2,013 distinct evaluations with 5,145 grades. The fitted decision and ending calculation took median .96 ms and maximum 3.87 ms, excluding camera, preparation and actuation. This is a batch replay timing with the recorded revision, without live timing guarantees.

These are isolated interventions. The simulator changes the arm in response to each motion, but the later camera packets, cues and opportunities remain those of the original games. No streak, qualification, new setup reliability or hardware claim. A stronger test would teach timing from movements with independently varied axes, then test a physical response that makes the earlier estimate necessary without sacrificing coordination.

## Reproduce

The audit and figure use only the standard library. Native replay and full policy reconstruction use the existing table environment. The CPU total of 443.95 seconds includes the two native runs (131.81 and 254.91), policy scoring (6.54 and 11.73), audit, figure, inspections and two test runs. Excludes brief shell checks and hashes. Nine tests passed. For regeneration use a disposable checkout retaining plans and old study inputs. Timings affect compressed file hashes. The later scripts pin the supplied earlier outputs.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1769_broad_table/files.sha256
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_broad_table.py
# Regenerate each output with its pinned inputs present and its destination absent
(ulimit -t 516 && taskset -c 2 .venv/bin/python -m scripts.continual.broad_table_native)
taskset -c 2 .venv/bin/python -m scripts.continual.broad_table_score
(ulimit -t 390 && taskset -c 2 .venv/bin/python -m scripts.continual.broad_table_challenge)
taskset -c 2 .venv/bin/python -m scripts.continual.broad_table_check
taskset -c 2 .venv/bin/python -S -m scripts.continual.broad_table_audit
taskset -c 2 .venv/bin/python -S -m scripts.continual.broad_table_plot
```
