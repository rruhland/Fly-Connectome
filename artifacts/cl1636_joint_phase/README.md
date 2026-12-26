# CL1636 · What the same arm learned at the table

[Protocol](PROTOCOL.md) · [Readout](../../scripts/continual/joint_phase.py) · [Practice](../../scripts/continual/joint_phase_practice.py) · [Score](../../scripts/continual/joint_phase_score.py) · [Fit](fit.json.gz) · [Results](results.json.gz) · [Follow-up](AUDIT.md) · [Audit](../../scripts/continual/joint_phase_audit.py) · [Evidence](audit.json.gz) · [Tests](../../tests/test_joint_phase.py) · [SHA-256](files.sha256)

**Reject the phase change.** Table experience cut first-drop motion prediction error from 2.364 to .718 encoder counts. It changed 60 of 64 first movements against starting empty and left both at 29 powered hits. Across all offers the learner gained six hits over empty, tied a wrong-arm history, and lost 13 hits and nine pairs against the unchanged motor.

## What the learner could use

[CL1550](../cl1550_relative_inverse/README.md) corrected pitch from a table response estimate. [CL1619](../cl1619_shared_lag/README.md) learned rate corrections from common delay. [CL1629](../cl1629_early_credit/README.md) pooled arm and optical inputs in a forest that lost to the optical comparator. Here the learner uses variations **between arms facing the same ball** to learn how joint timing should differ. A separate regression estimates the average advantage of each choice given the initial optical horizon and speed. There is no simulated search at play time.

Reissue small pitch movements from public table requests at 30 Hz on a simulated arm. On shoulder, elbow and wrist, regress each new rounded encoder change on ten recent command increments. Carry the normal equations across movements and clear transient history. Read out the integrated response after three, five and eight intervals. The first authorized optical observation and this nine-number estimate select one phase adjustment per joint from −1, 0 and +1 control interval. A positive adjustment adds one to the supplied horizon. The arguments change the [capped motor](../cl1608_drive_loop/README.md)'s continuous rate readout throughout that activation. Camera time, authorization, expiry, other joints and the motor's ordinary within-movement encoder learning stay intact. Updated receipts inform the next choice.

Practice used 56 earlier releases, 16 actuator assignments each and four preceding [CL651](../cl651_fresh_motion/README.md) table segments per history. Grade all 27 phase vectors from each unmodified prefix using [CL1612](../cl1612_feedback_practice/README.md)'s hit, displacement, rise, acceleration and settling objective. Subtract the unchanged value within each arm, then subtract each release's mean across arms. Regress this residual on similarly centered motor evidence and its interaction with optics. Only unmodified receipts teach the next practice offer. No backpropagation. The best single timing by practice hits was unchanged with 817 hits in 896 cases.

## Eight unfamiliar responses

Use the six permutations of three synthetic step shapes and two common extremes from the protocol. They retain the original held gains. All receive the assigned setup's even-index [CL641](../cl641_follow_games/README.md) table game before six bounce offers. Four setups supplied 17 complete scaled segments. The adjacent odd games supply nine separate probes. These are independent settled reissues of scaled movements. The underlying motor already practiced bouncing.

The same 24 development releases repeat under two contact laws and eight response assignments. Of 384 offers, 352 activated and 32 remained silent. Each branch receives its own rounded encoder feedback. Camera inputs and activation windows are archived and can become stale after the first changed write. Count consecutive powered hits from the second impact, requiring speed above 50 mm/s upward, subsequent rise at least 45 mm and impact before expiry. Every median was zero. No run reached three, four or eight powered hits. Wins and losses below count **hits gained and displaced by carry** against that row.

| Phase memory | First 64 | Hits | Offers with ≥1 / ≥2 | Won / lost | Changes on first write / anywhere |
|---|---:|---:|---:|---:|---:|
| Same table, continue | 29 | 185 | 157 / 28 | — | — |
| Freeze table estimate | 29 | 183 | 155 / 28 | 5 / 3 | 30 / 87 |
| Empty, continue | 29 | 179 | 151 / 28 | 9 / 3 | 81 / 257 |
| Wrong table arm, continue | 30 | 185 | 154 / 31 | 19 / 19 | 102 / 265 |
| Previous movement alone | 29 | 177 | 150 / 27 | 13 / 5 | 83 / 261 |
| Table first, then previous alone | 29 | 183 | 154 / 29 | 6 / 4 | 39 / 104 |
| Optical regression alone | 29 | 188 | 156 / 32 | 34 / 37 | 203 / 347 |
| Unchanged capped motor | 29 | 198 | 161 / 37 | 27 / 40 | 202 / 339 |
| Positive practice advantages only | 28 | 159 | 132 / 27 | 42 / 16 | 153 / 292 |
| Negative practice advantages only | 28 | 179 | 152 / 27 | 15 / 9 | 80 / 194 |

Carry reached 29, 25, 36, 30, 29 and 36 hits by offer. On the first offers alone it changed 30 opening writes versus empty, gained two hits and displaced two. Omitting setups 0 through 3 left hit margins of +6, +3, +2 and +7 over empty but −1, +2, +2 and +3 over frozen. It saved six pairs and displaced 15 against unchanged. It lost on mixed assignments 135/18 to 151/28 hits/pairs and won on the two uniform extremes 50/10 to 47/9. Just two hits came from the slow uniform arm. Rescoring the same contacts at 40 and 50 mm gave carry 228 and 135 hits versus unchanged 253 and 135. The previous Desk and delayed stresses reproduced all 96 CL1614 capped trajectories and scores. Carry scored 41 and 26 vs unchanged 43 and 21.

The all-axis medians below cover the active window. Rapid turns are totals. Peak travel covers 500 ms after expiry. Every issued command passed the inherited rate, acceleration, travel and stop checks.

| Phase choice | Issued / measured speed °/s | Jerk per speed s⁻² | Rapid turns | Peak travel ° |
|---|---:|---:|---:|---:|
| Carry | 25.01 / 16.64 | 494 / 444 | 162 / 96 | 3.455 |
| Empty | 25.19 / 16.70 | 489 / 444 | 165 / 95 | 3.384 |
| Unchanged | 25.45 / 16.65 | 486 / 450 | 173 / 103 | 3.606 |

## What transferred and what survived

In the exploratory [audit](AUDIT.md), predict the same unmodified bounce receipts before each movement's update. Average absolute errors in counts weight activations equally. Each cell gives the first five active intervals and the full active window.

| Response memory | First offers | Later active offers |
|---|---:|---:|
| Same table then continue | .718 / .607 | .448 / .429 |
| Freeze table | .718 / .607 | .690 / .592 |
| Empty then continue | 2.364 / 2.360 | .382 / .403 |
| Wrong table then continue | 2.843 / 2.766 | .876 / .874 |
| Previous movement alone | 2.364 / 2.360 | .400 / .413 |

Table experience helped most on the first movement. Once the arm had made bounce movements, starting empty predicted them better. On the original table movements before and after bouncing, carry's early error fell .139 to .126 while error over all 16 intervals rose .379 to .395. Independent table movements gave .168 to .147 early and .445 to .450 overall. Frozen retained its original accuracy by construction. No table game or return award was measured.

Separately replace each response on offers 4–6 with the one whose history was supplied to the wrong-arm control. Earlier commands, hits and receipts match the stationary histories. Over the 192 suffix offers, carry scored 57 hits and nine pairs, frozen 53/7, empty 55/10, previous alone 59/11, and unchanged 70/14. The initially wrong arm now supplied relevant prior experience and scored 66/13. On the original arm's independent table probes after the swap, carry's early and full errors rose to .257 and .593.

## Which timing could help?

The audit regraded each selected action from the unchanged motor's exact prefix. Matched decisions scored 184 hits and 27 pairs. All seven cyclic exchanges among the same arrivals scored fewer hits (159–173) and at least as many pairs (27–35). Across 352 activations, 176 had distinct achievable hit counts. The learned choice missed the best score 83 times. Within-release centered predicted advantages correlated .069 with centered hit differences. Practice also valued smoothness, settling and margins.

In a diagnostic with the evaluator's arm identity, choose one phase vector per response to maximize hits on three setups and test the fourth. Summed over omitted setups, correct identity gave 223 hits and 26 pairs, pooled 191/21 and wrong identity 191/26. Correct identity gained 40 hits and displaced 15 relative to unchanged, while losing 11 pairs net. Choosing in hindsight gave 214/21 for a single vector, 241/40 for one per response, 261/51 for one per arrival shared across arms, and 273/54 with both. These bounds use all outcomes and count repeated contact laws separately. They are unavailable to the controller. Test whether protecting an existing pair while learning the shared effect of arrival timing can preserve more of those wins. This study cannot demonstrate first-time skill acquisition, live vision, physical performance or qualification.

## Reproduce

Use the repository environment with C++17. Outputs open exclusively. Regenerate in a clean copy retaining both protocols and omitting the three generated gzip files. The scripts hash their inputs and verify the trained readout before evaluation. Eight tests passed, including regrading contacts, reconstructing setup omissions and checking each cached phase against a single current frame. One synthetic assertion was corrected after a symmetric panel yielded zero contribution from negative examples on the positive arm. No score or fitted model changed.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.joint_phase_practice
.venv/bin/python -m scripts.continual.joint_phase_score
.venv/bin/python -m scripts.continual.joint_phase_audit
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_joint_phase.py
sha256sum -c artifacts/cl1636_joint_phase/files.sha256
```

Single-core CPU including child processes totaled 52.18 s for experiments (9.80 s practice, 37.49 s primary replay, 4.88 s exploratory audit). The three test passes used 12.76 s in total, including 3.88 s for the final pass. Timed Python inspections added 5.72 s. Embedded stage timings stop before final serialization. Full files include timing fields, so compare regenerated data separately from the original file hashes.

## Related approaches

[Rapid motor adaptation](https://arxiv.org/abs/2107.04034) and [residual estimation of heterogeneous treatment effects](https://arxiv.org/abs/1712.04912) offer two useful comparisons. Here a measured impulse response supplies the context. Matched versions of the incoming ball permit direct subtraction of the mean effect across arms. These are background pointers from prior knowledge. Access to the abstracts returned HTTP 403 during this study.
