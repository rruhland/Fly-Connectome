# CL1789 · Preparing the arm left room for quieter wrist motion

**Keep the existing players.** The online speed learner tied the unadjusted arm on legal returns. A follow-up found a narrower movement result. After early preparation on 228 recorded table approaches, moving some wrist flex demand earlier preserved all 183 ordinary legal returns and cut rapid measured turns from 206 to 140. On the very same approaches, waiting for the usual cue before moving turned 180 legal returns into 146 with that wrist adjustment. These are assisted, isolated simulations. The quieter motor is a hypothesis for independent testing.

[Primary plan](PROTOCOL.md) · [Player](../../scripts/continual/joint_ceiling.py) · [Native reissue](../../scripts/continual/joint_ceiling_native.py) · [Scoring](../../scripts/continual/joint_ceiling_score.py) · [Results](results.json) · [Tests](../../tests/test_joint_ceiling.py) · [File hashes](files.sha256)

![Paired rapid turns, legal and stable returns and measured speed](turns.svg)

## Where the wrist change worked

The [final comparison](PREPARATION.md) crossed the same wrist intervention with three ways to approach each [CL1609](../cl1609_split_pace/README.md) arrival. One starts a learned motion on the first inward packet, the next waits but keeps the same cue blend and optical revision, and the last uses the [CL908](../cl908_intercept_memory/README.md) motor at the cue without later revision. The fourth row in the chart is the separate CL510 roster with the CL908 motor. No rate disturbance here. The wrist intervention compares the requested travel through the estimated meeting time with travel available at .40 normalized stride per read. Spread missing displacement over earlier spare capacity using a squared sine window. Preserve up to .03 more of the original request at untouched peaks. Only wrist flex commands change.

- **Prepared.** 108 observed motions changed. The first follow-up in each launch stayed at 40/48. Stable returns went from 168 to 169, two gains and one displacement. Omitting the best contributing launch removed the net stable gain. Across both panels measured RMS speed .912 → .908 rad/s, jerk 476 → 447 rad/s³, jerk per speed 522 → 493 s⁻². Issued jerk per speed **increased** 318 → 322. No rapid issued turns. Over 188 matched 100 ms holds, mean total measured joint travel .0502 → .0438 rad. Worst .1321 unchanged. Peak excursion beyond the endpoints, summed over axes, .0520 rad unchanged.
- **Waiting.** First follow-up 40 → 32. On CL914 89 → 69 legal, CL1102 91 → 77. Overall one gain and 35 displacements. Measured RMS speed fell 6.2%. A descriptive check summed the difference in wrist requests up to the decoder's final estimated meeting time. All 35 losses occurred in the 93 cases exceeding .01 rad absolute difference. Prepared exceeded this amount on 18 and lost none. The 90th percentile difference was .382 rad waiting vs .009 prepared. This includes any fourth-read revision. It cannot justify a decision at the earlier cue or establish actual wrist travel.
- **CL908.** On the same 228, one gain and 32 displacements. On 93 CL510 approaches 80 → 73 legal with seven displacements. No general transfer.

[Native comparison](../../scripts/continual/joint_ceiling_wait.py) · [Reconstruction](../../scripts/continual/joint_ceiling_compare.py) · [Results](preparation.json)

## What the arm learned during a change

The primary experiment started with the early approach. A simulated rate interface discarded excess requested increments on pan and roll for twelve CL914 launches, and shoulder and flex for twelve CL1102 launches. Each panel had six ordinary launches before and after. The values are stress cases. A stride corresponds to 5.2 rad/s, so a normalized request of .40 corresponds to 2.08 rad/s. [Desk 65](../cl1473_desk_bandwidth/README.md) provides no comparable high-speed calibration. At the end of each movement, the learner used its own delivered encoder readings rounded to 4096 counts per turn and its own issued commands to infer one speed ceiling per axis. It required six quiet terminal commands and three nearly identical encoder readings. The five estimates persisted into later approaches, without access to the assigned caps, contact, outcomes or simulation state. During the next movement it redistributed demand from the ordinary cue onward, allowing the original revision only at read four.

| Rule | Changed legal / stable, 113 | Restored, 85 | All, 228 | Measured rapid turns |
|---|---:|---:|---:|---:|
| Ordinary requests | 88 / 78 | 73 / 70 | 179 / 166 | 166 |
| Carry estimates | 88 / 79 | 73 / 70 | 179 / 167 | 164 |
| Clear at launch | 89 / 80 | 73 / 70 | 180 / 168 | 162 |
| Rotate two axes | 79 / 68 | 73 / 69 | 170 / 155 | 156 |
| Strict clipping at estimates | 88 / 78 | 73 / 69 | 179 / 165 | 149 |
| Fixed .40 | 89 / 80 | 73 / 71 | 180 / 169 | 79 |
| Given caps, grading control | 89 / 80 | 73 / 70 | 180 / 168 | 162 |
| No disturbance throughout | 92 / 80 | 73 / 70 | 183 / 168 | 198 |

Carrying gained 10309 leg four and displaced 3118 leg two against ordinary. On the first five approaches after each change, carry scored 7/10 vs 6/10 ordinary. The later totals were 81/103 vs 82/103. The first approach after each change totaled 1/2 for both. Carry identified all five caps within .015 on 93/113 changed approaches vs 51 resetting. Leaving a little ordinary excess exposed restoration on 75/85 vs 36/85 strictly clipping, with no extra legal returns and 83 vs 60 rapid turns there. The policy timings exclude camera and physics. Median extra redistribution and update took .13 and 1.33 ms, with maxima of 17.48 and 26.66 ms under shared load. No real-time guarantee.

## Testing alternatives and joint coupling

The [first follow-up](CHALLENGE.md) removed the disturbance. Fixed redistribution on all axes cut measured rapid turns 205 → 100 and lost three legal wins on 228. Clipping to .43 alone lost two. Waiting until the rounded meeting estimate to clip also lost two. Of 149 changed movements with a baseline contact, 107 changed before actual simulated first contact. The two losses began half a read and 1.625 reads early. Assigning redistribution only to joints previously seen reversing rapidly earned 180, vs 182 clearing flags at each launch. All five were flagged before CL510. Updating there tied frozen and wrong assignment at 70/93.

[Challenge runner](../../scripts/continual/joint_ceiling_challenge.py) · [Independent flag check](../../scripts/continual/joint_ceiling_check.py) · [Results](checks.json)

The [joint intervention](COUPLING.md) crossed wrist flex and the remaining axes. **Shoulder commands never changed.** Altering just wrist flex reduced measured rapid shoulder turns 109 → 83 on prepared approaches and 33 → 22 on CL510. Before the earliest contact on 200 and 83 common hits, rapid shoulder turns were zero throughout. The test could not separate arm coupling from contact effects. On the prepared panel the four-way common window gave 205 → 139 turns across all joints. Pairwise windows in the chart retain one more turn per role. The wrist-only rule met the descriptive smoothness and win criteria on that panel alone.

[Native interventions](../../scripts/continual/joint_ceiling_coupling.py) · [Audit](../../scripts/continual/joint_ceiling_audit.py) · [Results](coupling.json)

## Evidence limits and reproduction

All three follow-ups are exploratory. Preserve the historical optical sequence, assisted forecasts and cue, with prior CL908 teacher practice and CL909 early rate training where applicable. Reissue native motion on each matched cut with an independent tape engine. Count a nominal success as stable only when both ±1 mm initial ball height checks on that tape also succeed. A turn requires two opposite adjacent increments, both over .001 rad in absolute value. A rapid turn repeats within three reads. Compare through the last shared encoder sample at 60 Hz within each comparison. The simulated holds cannot establish physical settling. The signs and rapid turns in scoring use the native sampled angles, while the association learner rounds its inputs to encoder counts. No complete games, new qualification, hardware, bounce transfer or shared body learning claim.

17 tests passed. Measured shell CPU 552.29 seconds including compiler children, native runs, scoring, figure, three test runs and one incomplete inspection that omitted updating flags. Excludes brief shell checks, archive inspection and hashes. For verification use the committed outputs. For regeneration use a disposable copy with the target output absent, preserving pinned inputs for each stage. Timings affect output hashes. Run the two contexts in separate processes to compile the appropriate horizons.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1789_joint_ceiling/files.sha256
taskset -c 4 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_joint_ceiling.py
# Individual regeneration commands
(ulimit -t 460 && taskset -c 4 .venv/bin/python -m scripts.continual.joint_ceiling_native)
taskset -c 4 .venv/bin/python -m scripts.continual.joint_ceiling_score
taskset -c 4 .venv/bin/python -m scripts.continual.joint_ceiling_challenge early
taskset -c 4 .venv/bin/python -m scripts.continual.joint_ceiling_challenge cue
taskset -c 4 .venv/bin/python -m scripts.continual.joint_ceiling_check
taskset -c 4 .venv/bin/python -m scripts.continual.joint_ceiling_coupling early
taskset -c 4 .venv/bin/python -m scripts.continual.joint_ceiling_coupling cue
taskset -c 4 .venv/bin/python -m scripts.continual.joint_ceiling_audit
(ulimit -t 165 && taskset -c 4 .venv/bin/python -m scripts.continual.joint_ceiling_wait)
taskset -c 4 .venv/bin/python -m scripts.continual.joint_ceiling_compare
taskset -c 4 .venv/bin/python -S -m scripts.continual.joint_ceiling_plot
```
