# CL2146 · Learn how the ball should leave the blade

**A starting posture learned from earlier drops made a large difference in simulation. The ordinary desk still lacks repeated lifts.** At the earlier 8 / 4 simulated rate, on 768 varied projected drops the learner earned 170 pairs vs 69 from neutral. On 64 higher desk reconstructions it earned 27 vs 16. With rolling paired MJPG images it earned four vs zero in 16 higher attempts. All four came from one surface. Neither player earned an ordinary-height pair in 16 image attempts. Keep this approach for simulated practice. No physical setting, motion or authorization follows.

[Protocol](PROTOCOL.md) · [Paired intervention fit](fit.json) · [Pilot](pilot.json) · [Rolling plan](TRANSFER.md) · [Results and checks](summary.json) · [Image plan](PIXELS.md) · [Online memory](../../scripts/continual/learned_aim146.py)

## How a miss can teach the next movement

The previous [CL2136](../cl2136_drift_read/README.md) observations predicted sideways drift. Altering the active movement cost triples. Here the active joint feedback and the way it learns from face motion stay unchanged. Before the first offer the posture is always neutral. Practice in 128 simulated installations used five shared pitch offsets and four ordered releases per offset. We compared the effect of each achieved offset on apparent ball velocity and on useful lift counts against the same neutral release.

The direction that helped changed with the earlier optical deflection. A within-offer quadratic fit located the neutral speed where a small starting adjustment stopped helping. These targets were **+57 and +87 apparent mm/s** at 8 / 4 and 12 / 6 respectively. One additional reached count on each pitch joint changed the observed speed by about 12.7 mm/s. The RMS discrepancy was 28.1 mm/s. The fitted target describes a side-camera measurement and includes projection, flight, incoming drift and spin. It cannot establish a physical blade angle.

At the public rising cue, omit the velocity that crossed the turn. Average at least two usable side velocities in the next 135 ms. Subtract the observation from the desired velocity and convert that error to a correction to the *measured* common pitch offset. Keep three recent estimates, attenuate the first by 20%, and compensate half a small same-direction tracking shortfall. The next movement toward that estimate uses bounded increments, with a simulated limit of 16 counts on the starting offset. A missing lesson leaves the estimate alone. An observed turn can help even on an attempt with no powered lift. No grade enters this rule. No backpropagation, setup labels or simulated plan in the actor.

The active motors are [CL2130](../cl2130_power_practice/README.md) at 8 / 4 and [CL2135](../cl2135_keep_motion/README.md) at 12 / 6. These rates are simulated pitch increment and increment-change bounds per read. Keep both local and absolute ±34 reference bounds. Reached encoder positions can exceed these bounds. Every score counts consecutive powered lifts starting with physical contact two. Require upward face speed over 50 mm/s and simultaneous rise and separation of at least 45 mm. Count every offer, including waits.

## New synthetic installations

128 histories of six offers for each rate and comparator. Cells give openings / pairs / triples / fours / eights. The active feedback continues updating except where indicated.

| Posture rule | 8 / 4 | 12 / 6 |
|---|---|---|
| Learn from each usable turn | 455 / 170 / 58 / 13 / 1 | 446 / 249 / 104 / 46 / 5 |
| Always neutral | 366 / 69 / 20 / 3 / 0 | 389 / 125 / 52 / 22 / 1 |
| First usable lesson only | 437 / 167 / 58 / 11 / 0 | 443 / 225 / 89 / 42 / 3 |
| Opposite correction | 241 / 52 / 15 / 1 / 0 | 263 / 93 / 42 / 17 / 4 |
| Aim for zero sideways speed | 464 / 156 / 47 / 18 / 3 | 461 / 238 / 88 / 32 / 2 |
| Treat request as achieved | 457 / 169 / 60 / 17 / 2 | 454 / 254 / 107 / 44 / 8 |
| Best practice constant | 382 / 87 / 21 / 9 / 0 | 322 / 102 / 35 / 15 / 1 |
| [CL2090](../cl2090_measured_posture/README.md) readout on available observations | 421 / 120 / 37 / 9 / 0 | 441 / 190 / 75 / 35 / 4 |
| Posture learning with face learning off | 459 / 172 / 55 / 14 / 1 | 448 / 250 / 109 / 49 / 10 |
| Both off | 367 / 70 / 18 / 4 / 0 | 389 / 127 / 54 / 27 / 4 |

* At 8 / 4, both carry and neutral opened 57 times with 11 pairs and four triples on the first 128 attempts. On the second attempts, 76 / 35 / 10 vs 66 / 10 / 3. Overall 106 pairs gained and five lost. Removing the best installation left 131 more pairs plus triples. Compared with first-only, the net advantage on this measure was three and fell to −1 after omission. At 12 / 6 that advantage was 39 and remained 35. The extra encoder compensation and earlier face updates had no consistent advantage.
* At 8 / 4 among 617 matched measurable later attempts, mean absolute optical error fell from 174 to 65 mm/s. Second contacts missing before the scoring cutoff fell from 250 to 133. Among the 509 offers with both second contacts, mean upward speed barely changed, 148 to 150 mm/s. Missing third contacts after a powered opening fell from 196 of 366 to 95 of 455. The mean common third-contact speed rose from 27 to 47 mm/s, still below the power threshold. More offers reach the blade, but momentum often runs out.
* The [initial check](check.json) reproduced the two neutral motors on 48 offers. An independent public reissue of 1,137 active decisions across 48 adjusted starts matched, including reached offsets, absolute bounds, grades and expiry travel. At least one settled pitch reading differed from the request on 46 of 48.

## Rolling cameras and recorded clocks

Eight familiar interpretations of the same eight underlying releases. The ordinary and 160 mm higher panels share these releases. Opposite tilt changes the inferred blade angle at the higher placement. 64 offers per cell, showing openings / pairs / triples / fours. No eights. The same earlier simulated reference, clocks, deadlines, registration and optical eligibility apply to both histories. No lessons from interrupted exchanges. The CL2090 adaptation requires an incoming velocity and consequently misses some lessons at higher placement.

| Profile and condition | Learning | Neutral | First lesson | Aim for zero |
|---|---|---|---|---|
| 8 / 4 ordinary | 38 / 5 / 0 / 0 | 35 / 1 / 0 / 0 | 39 / 5 / 0 / 0 | 37 / 6 / 1 / 0 |
| 8 / 4 higher | 56 / 27 / 3 / 0 | 48 / 16 / 0 / 0 | 56 / 26 / 1 / 0 | 53 / 21 / 2 / 0 |
| 8 / 4 opposite tilt | 40 / 14 / 0 / 0 | 32 / 8 / 0 / 0 | 39 / 10 / 0 / 0 | 39 / 8 / 0 / 0 |
| 12 / 6 ordinary | 49 / 23 / 11 / 3 | 47 / 15 / 6 / 0 | 48 / 24 / 12 / 3 | 45 / 22 / 6 / 1 |
| 12 / 6 higher | 46 / 41 / 20 / 7 | 47 / 37 / 12 / 5 | 45 / 41 / 15 / 6 | 37 / 27 / 10 / 4 |
| 12 / 6 opposite tilt | 41 / 26 / 8 / 1 | 29 / 15 / 2 / 0 | 41 / 23 / 4 / 1 | 38 / 13 / 1 / 0 |

At 8 / 4 the ordinary gain of four pairs came from two interpretations. Higher gained 15 pairs and displaced four, with +6 after omitting the best interpretation. All three triple gains came from two interpretations with speed-dependent restitution. All 8 / 4 counts above survive truncation at the last acknowledgment on interrupted attempts. At 50 mm the higher carry earned 25 pairs and two triples vs 13 and zero. At 12 / 6 the higher grade lost one opening and two of its triples disappear with the stricter clock truncation.

**Evidence correction.** The first rolling adapter incorrectly suppressed all lessons without a pre-turn velocity. The [correction](EXPOSURE.md) uses the measured turn time even when it is the first observed velocity. The velocity at that instant is always discarded. At 8 / 4 higher, usable updates went from eight to 48. The earlier restricted result was 48 / 19 / 2. Preserve those diagnostic files and use the [corrected runs](exposure/) for higher and opposite tilt. Ordinary already had complete evidence. Each recorded decision was reissued separately from public observations and each timed receipt series was reintegrated for grading. Cache only exact same-setup, same-chronology starts with identical mode, reference and carried face weights.

**Additional movement.** Each simulation assumes independent safe return to a known neutral and a clear interval. Preparation moves at up to three counts per read, with change at most two. In nonzero 8 / 4 starts the median preparation was 200 ms ordinary and 233 ms higher before a further 1.2 s simulated settle. The blade moved a median 9.1 / 12.3 mm in total, including 5.0 / 5.9 mm after the last preparation command. It still traveled 0.054 / 0.067 mm in the last 400 ms in this model. The camera registration assumes the resulting pose holds before release. No physical evidence here certifies that a blade has settled or a hand is gone.

Median 3D path in the 500 ms after expiry changed from 17.6 to 15.9 mm ordinary and 20.4 to 18.9 mm higher at 8 / 4. Simulated measured jerk per speed changed from 642 to 614 and 575 to 604 s⁻². At higher placement mean measured speed rose from .211 to .228 rad/s and issued jerk per speed rose from 688 to 714 s⁻². Abrupt measured pitch reversals rose from 11 to 30 ordinary and from 20 to 31 higher. Absolute shoulder readings reached 39.7 counts. At 12 / 6 higher, post-expiry path increased from 18.3 to 22.4 mm. These costs and the [limited measured recovery range](../cl2140_reverse_load/README.md) argue against changing hardware or the operating profile.

## Rolling paired MJPG

The first constant and variable interpretations outside the [earlier image roster](../cl2111_reversal/IMAGES.md), rooms 1 and 5. Sixteen offers per height at 8 / 4. A complete-image simulator still uses modeled hands, cameras, actuator response and ball dynamics.

* [Ordinary](old-ordinary-pixels.json.gz) gave eight openings and zero pairs vs seven and zero. The matching projection subset produced identical powered counts on every attempt.
* [Higher](old-higher-pixels.json.gz) gave eleven openings and four pairs vs ten and zero. The projection subset gave 13 and five vs ten and zero. One opening was displaced. All four pairs survived 50 mm and stricter timing. They came from **one** speed-dependent interpretation, where the requested starting offset saturated after the first miss and stayed there. This cannot establish benefit from further writes. Median hold travel fell from 20.1 to 15.7 mm, but measured jerk per speed increased from 573 to 624 s⁻². No triples.

The predeclared image gate failed at ordinary height. The small sample does not identify the real material law or establish reliable sustained bouncing.

## When the tilt changes

Two synthetic development comparisons, each 128 histories of six baseline, six opposite-tilt and six restored offers per rate. Shared arms, material and optics within a history. Count pairs plus triples throughout this section. A triple contributes two. Never announce the transition to the active player.

* In the [initial switch test](change.json), 8 / 4 carry earned 670 vs neutral 370, first-only 592 and a diagnostic told when to clear 800. Restricting lessons to offers that opened earned 600, and to failures alone 461. At 12 / 6 these comparisons gave 926 vs 579, 845 and 1,097, with 797 from openings only and 657 from failures only. These two ablations require outcome gates unavailable to the live player. All ordinary actors use only the optical response. On both rates the first two attempts after either change lost to neutral.
* A [new rule](SWITCH.md) subtracts the measured starting posture's learned optical effect from each usable speed. If this inferred neutral deflection differs from the current mean by more than four times the practice RMS discrepancy, about .113 m/s, start a new local estimate using that just-completed offer. Also test [retrieving an earlier estimate](../../scripts/continual/learned_aim146_recall.py) that agrees within that band. The current pitch measurements, optical mark, reference and held lesson history suffice.

| [New comparison](switch.json) | Stable 8 / 4 | Changed 8 / 4 | Stable 12 / 6 | Changed 12 / 6 |
|---|---|---|---|---|
| Clear stale estimate | 903 | 781 | 1,235 | 1,107 |
| Retrieve earlier estimate | 905 | 778 | 1,241 | 1,106 |
| Latest lesson alone | 862 | 757 | 1,154 | 1,066 |
| Previous three-lesson memory | 904 | 697 | 1,245 | 1,011 |
| Neutral | 333 | 325 | 476 | 516 |
| Told when to clear | 904 | 791 | 1,245 | 1,124 |

At 8 / 4 the automatic clearing rule earned 17, 38 and 49 in the first three attempts after the tilt changed vs 16, 22 and 34 without it. On restoration it earned 11, 54 and 55 vs 11, 24 and 33. Neutral earned 20 on the first restored attempt. It still takes an observation to notice the change. The detector cleared 33 and 41 times on the 2,304 stable offers per respective profile. Retrieval activated 117 and 113 times on changed offers but trailed clearing by five and two on the last five restoration attempts. **Keep the simple change detector as a synthetic development candidate.** There is no demonstrated benefit of retaining a bank of contexts. The new detector was never used to obtain the earlier desk counts.

The measurements support correcting alignment with a prior miss. Continuing after the first lesson paid off most clearly when conditions changed. Sustaining height on an ordinary, weak bounce and recovering without sharp reversals remain open. Future comparisons should preserve a neutral first offer, the first-lesson control and exposure order, then challenge a changed camera and surface independently of tilt. Nothing here tests physical coordination, autonomous clearance, a complete return to neutral, skill transfer to table tennis or retention there.

## Reproduction

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate checkout with earlier artifacts present. Keep the Markdown plans and omit all generated CL2146 outputs before rerunning. The [summary](summary.json) checks local dependency hashes. The rolling records include the upstream commit and digests of the public inputs. Timing uses [the pinned public reference](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65). Process CPU totaled 546.86 seconds for the recorded checks, practice, trials and scoring, including the first restricted exposure comparisons. Excludes subprocess compilation, unlogged preparation checks and tests.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
for stage in check train panel desk exposure change pixels switch score
do
  taskset -c 0 .venv/bin/python -m "scripts.continual.learned_aim146_${stage}" || exit 1
done
taskset -c 0 .venv/bin/python -m pytest -q tests/test_learned_aim146.py
```

[Tests](../../tests/test_learned_aim146.py) · [Decision](decision.csv) · [Checksums](files.sha256)
