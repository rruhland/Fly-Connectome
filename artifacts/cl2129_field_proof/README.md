# CL2129 · Is there still time after checking the fingers?

[Explore camera timing and joint feedback](timing.html) · [First plan](PROTOCOL.md) · [Changed optics](TRANSFER.md) · [Second look](SECOND_LOOK.md) · [Size check](SIZE.md)

**Development simulations only. Neither camera test establishes that a ball is free or that the arm has clearance.** All arm movements used simulated free drops. No hardware, launcher, settings, private recordings, protected evaluation, or physical permission.

## What reached the learner

The [earlier paired cue](../cl2092_ready_clock/README.md) compares a side descent against gravity, with a second displacement in a fresh wrist measurement. It triggered on every ordinary carried ball. [CL2119](../cl2119_isolation/README.md) examined a later impulse at the low point. By then the first descent could be over. The new test asks whether there is usable visual evidence during descent. No clean reference image, release time, hand color, detection from a later read, hidden camera pose, simulator phase or teacher is supplied to the observer.

1. The [first check](../../scripts/continual/field_proof129.py) measures new structure alongside and below a moving orange ball against an earlier view of the held ball. It compares local pixels with brightness compensation, excluding the previous ball and the upper area occupied by the original fingers. Both views need central chroma and little change outside the streak. If a check fails, the actor can examine a new paired descent.
2. This kept 8/8 free starts on the original camera at the same read, median 58.6 ms before passive contact. All 8/8 carries, 8/8 copied descents, 8/8 bottom supports, 8/8 rear supports and 8/8 still holds were withheld. The side image alone would have admitted 15 supported offers and the wrist 16. In changed cameras this test retained only 17/27 available genuine starts. Seven of nine visible mistakes were on pale gloves. Stop the descent-only comparison.
3. The [second check](../../scripts/continual/field_proof129_dual.py) adds an observation of the original hold. Require visible change on both flanks of the held position in at least one view for an early start. If evidence remains uncertain, continue watching for the first CL2111 impulse with CL2119 contrast evidence in both views. That is the only later chance. Both cues feed **the identical acquired CL2092 direct feedback**. The change is hand-designed perception. Learning still concerns the motion readout through a speed-dependent rebound curve and joint response from previously confirmed actions.

The waiting comparison ends 450 ms into the motion. The rows below cover 16 presentations of each kind across two families, a variable set of grips, shutters and camera poses and a patterned background with shading, a rotated hand and different white balance in each camera. The two first rows are free. Any start in the remaining rows is a mistake. The hidden-support case moves the ball along a supported trajectory with the restraining object invisible. All hands are simulated silhouettes.

| Changed presentation | Paired cue | First check | Revised early | Later fallback | Combined | Later only |
|---|---:|---:|---:|---:|---:|---:|
| Hand lifts | 14 | 13 | 12 | 3 | 15 | 15 |
| Fingers follow | 13 | 4 | 4 | 3 | 7 | 6 |
| Held by fingers | 13 | 1 | 0 | 0 | 0 | 0 |
| Held by glove | 13 | 7 | 0 | 1 | 1 | 1 |
| Rear stem | 14 | 1 | 1 | 0 | 1 | 0 |
| Hidden support | 14 | 13 | 12 | 2 | 14 | 11 |

The combined comparison retained all eight original free starts without waiting for reversal. On changed cameras 16/32 starts preceded the first passive contact and 22/32 preceded the second. It admitted 2/48 visible supports and 14/16 hidden ones, compared with 40 and 14 on the earlier paired cue. Later only accepted 21 free and one visible support. A camera signal can arrive after a person has merely reversed a supported descent. The two sensor rules make different mistakes. The later check let through one glove and the early check missed one rear stem. There was no movement or learning from any supported case.

## Free movement on the Ready clock

Each history starts anew with a settled neutral reference. [CL2048](../cl2048_desk_fit/README.md) supplies inferred releases for the same eight historical cases in order. Desk A and Desk B are constant-restitution hypotheses 2348 and 2873, with [CL2092](../cl2092_ready_clock/PROTOCOL.md) cameras and timings. Two patterned histories apply the speed-dependent interpretation 2126 to the same eight case IDs with the [CL2119 shifted optics](../cl2119_isolation/WINDOW.md), once with withdrawal and once with partial following. The release states differ between hypotheses. The patterned histories share the same inferred release states. No across-setup generalization follows from their difference.

A strike counts from contact two onward, in sequence. Require upward face velocity above 50 mm/s and at least 45 mm of simultaneous rise and clearance above the moving face before expiry. Every offer counts, including inaction. The simulator uses the original blade response, 22 physics samples per 30 Hz interval and the CL2087 coupled joint model. The arm keeps moving under its previous reference up to acknowledgement and continues for half a second after stopping. Pan and roll are measured in the comparisons but stay fixed. The learned shoulder, elbow and wrist flex are limited to 8 counts of change per read, 4 counts of change in rate and 34 from the starting position. Nominal simulation limits do not describe an approved hardware profile.

Paired and reversal cues compete for the first start. A rejected early check leaves the learner waiting. All six comparisons share one acquired motor. In the frozen comparison the learner discards each lesson. The earlier paired comparison keeps its archived timing. The other comparisons add 5 ms to every paired test and 10 ms to the first reversal test, even if the evidence is rejected. The long-delay comparison charges 10 ms for either. These are timing allowances in simulation. Failed reads and movement after a stop still count.

The 16 prior paired records from Desk A and B reproduced exactly, including rounded proposals, receipt times, movement hashes and retained memory. None achieved two returns. The combined observation retained all 15 paired starts and recovered Desk B's fourth offer on the first upswing at 327 ms, for a single powered return. Both desks improved from four successful offers with frozen memory to five with memory. Each gain was on the **same historical third release**, so the result supports one case, repeated in two reconstructions. In Desk A the wrist target at 158 ms was +9 counts with memory and +12 frozen, after two earlier lessons. The second contact had +237 vs +231 mm/s of upward motion. Rise with clearance was 48.14 vs 44.97 mm. Raising the criterion to 50 mm loses this result.

In the patterned view with withdrawing fingers, a late reversal at 328 ms recovered the fourth offer. The paired observer alone missed it entirely. The same trained controller made three returns, compared with two after discarding previous lessons. The second, third and fourth offers each reached three, with 1, 3 and 2 respectively when frozen. This is also the speed-dependent reconstruction. A camera change alone cannot explain the difference between installations.

In the patterned view with following fingers, offers six and seven timed out. The charged paired comparator would have scored two and three respectively. Combined evidence gained five returns across offers one and four, gave back two across offers two and three and lost five on the withheld offers. This history alone ended down two. The combined observer's pooled two-return advantage over paired disappears if the best room is omitted. Reversal alone missed much of the opportunity.

| All 32 free offers | Starts | At least one | Pair | Triple | Total powered |
|---|---:|---:|---:|---:|---:|
| Original paired | 29 | 23 | 10 | 6 | 39 |
| Paired with delay | 29 | 23 | 10 | 6 | 39 |
| Reversal only | 27 | 15 | 6 | 2 | 23 |
| Combined, frozen | 30 | 22 | 6 | 3 | 31 |
| Combined, learning | 30 | 24 | 11 | 6 | 41 |
| Combined, longer delay | 30 | 24 | 11 | 6 | 41 |

No comparison reached four or eight at 45 mm. These are 32 presentations of **eight cases**, with a second view of the same speed-dependent trajectories, drawn from selected historical activations. No population success rate follows. The powers in this table include failed attempts at zero.

## What changed on the arm

On the four first offers, the carried and frozen actors issued exactly the same movements and made six returns. On later offers memory changed all 26 active sequences and made 35 returns vs 25. Before each first differing issue the entire sequence of observations and receipts matched. In every such case the dense motion, rounded dense motion and at least one later matching-time encoder sample diverged. Nine offers gained between one and two powered returns each. None lost a powered return at the 45 mm criterion. At 25 mm there were 30 / 14 / 7 combined singles, pairs and triples vs 29 / 10 / 5 frozen. At 50 mm there were 21 / 10 / 2 vs 19 / 6 / 1. The original paired rule alone had five triples at 50 mm. Extra delay changed 28 of 32 issued sequences without a score change at 45 mm. It produced four triples at 50 mm.

There were 26 early starts and four later starts on the combined clock. Across the 30 attempted drops, five initial contacts occurred by first acknowledgment and only nine showed measured joint movement before this impact. No first contact cleared the face speed requirement. At contact two the first acknowledged command was a median 269 ms old and all 30 had already shown encoder motion. The median face velocity was +262 mm/s and 24 of 30 reached 45 mm rise with separation. Of 25 third contacts only 18 had enough speed. The first issued pitch changes had eight distinct combinations, 21 of the 30 using −4, +4, +4 counts. In Desk A’s third offer, the first changed proposal differed on wrist flex. Later readings show the changes in measured motion and camera feedback. The [timeline](timing.html) opens on that case. The displayed camera gap is an approximate side separation using the registered scale, less 26 mm for ball and blade, visible only after the consuming read. The replay uses no post-contact field values.

| Mean per active offer | Combined | Frozen | Earlier paired |
|---|---:|---:|---:|
| Target RMS speed, rad/s | 0.255 | 0.274 | 0.257 |
| Arm RMS speed, rad/s | 0.195 | 0.220 | 0.198 |
| Target jerk / speed, s⁻² | 816 | 763 | 779 |
| Arm jerk / speed, s⁻² | 606 | 560 | 584 |
| Target reversals per second | 8.23 | 7.85 | 8.26 |
| Arm reversals per second | 5.67 | 5.70 | 5.86 |
| Arm travel in next 500 ms, counts | 7.76 | 15.17 | 7.57 |

This includes idle and retained movement at 30 Hz over two seconds. Reversals count above 0.03 rad/s within three samples. Dense arm measurements use the simulated continuous response sampled at 30 Hz, with unrounded encoders for movement metrics. The slower learned motion has **higher normalized jerk** than frozen. Peak travel after the stop remains 32.2 counts. On 26 of 29 retained intervals with a subsequent valid measurement, the sampled joints still moved. Holding the command does not stop the body.

## What was actually timed

The [audit](summary.json) checked all 8,469 regular exchanges in 192 free attempts. Desk 65 gives 205 completed active exchanges across cases 51–58. Simulated Ready waiting starts 233 ms before the inferred release, with earlier delivered frames at the first read and the CL2092 idle scheduling rule. Simulated active motion uses the recorded intervals by ordinal after the new cue. For the combined actor, 132 of 846 active exchanges needed median stage timings because the write status differed, with a further 118 beyond their available stage history. Timing interruptions ended eight attempts and withheld their updates. Two never started. The other 22 reached optical expiry and each supplied a lesson.

The extra camera checks measured here include selecting already processed pairs and computing the proposal on a shared CPU. Across all stationary tests of the revised rule, 217 early checks took a median 2.21 ms wall, p95 3.55, maximum 30.26 and p95 2.94 ms thread time. Seven exceeded the 5 ms charge. For 83 late checks the corresponding figures were 2.76, 3.76, 12.29 and 3.40 ms, with one over the 10 ms charge. The camera rendering, detection, bus and hardware scheduler are outside those measurements. The budget comparison does not cover every delay or guarantee real-time execution.

## Larger apparent balls

The median maximum observed radius within 150 ms of activation was 1.56 times the held value in the eight public physical traces, with seven above 1.45. The eight earlier paired simulations on Desk A had a median 0.94 and none above 1.45. The two observers may differ in their reference and segmentation. This discrepancy motivates the [measurement stress](SIZE.md).

An additive size increase proportional to observed closing speed through a 31 ms shutter moved the Desk A median maximum to 1.27. **It still failed to reproduce any of the seven enlarged physical examples.** Of the 32 offers, two first diverged from the archived movement on activation itself. The following-fingers comparison would have withheld the original starts on offers five and eight at 147 and 123 ms. Stop the comparison there because later inputs would be different. On the two fully repeated histories, Desk A and the selected patterned withdrawal, all movement hashes and memory updates remained unchanged with and without learning. Mean subsequent travel was 6.34 vs 15.54 counts on Desk A and 6.80 vs 15.26 on the patterned withdrawal. This is a limited change to a measured radius. It cannot establish transfer to real pixels, which may include missing centers, incorrect pairings, glare, clipping and different processing costs. See [results](size.json).

**Decision.** Keep the observer for offline comparison and the viewer for checking feedback timing. Reject a change to the motor or clearance procedure. Recheck matched unannotated images, acknowledgments and evidence of a free ball independent of either camera before interpreting a physical start. Fresh desk and body histories would be needed to establish a motor advantage. Do not infer safety or an expected next-day result from these numbers.

## What timing can be checked

[Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) published the timing of actual host reads and completed writes. It omits the images, most of the waiting history, and wrist positions. It cannot reproduce either image cue. The public Desk 58 movie is a spectator simulation. A matched pair of existing [DropClips](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/drop_clips.py) and [Ready v3 numeric logs](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/practice.py) can provide evidence about the host clock if all necessary pre-trigger exposures are present. They remain local. Clips are JPEG copies, cropped to begin no earlier than 600 ms before activation. Re-encoding can change a decision. Use saved completion times, the consuming read and the already paired, already rotated wrist observations. Apply any side registration to the original side pixels only once. A camera stamp cannot establish the shutter midpoint or verify contact.

## Reproduce

The [camera checks](../../scripts/continual/field_proof129_dual.py) are separate from the [simulation](../../scripts/continual/field_proof129_play.py). The [observer audit](../../scripts/continual/field_proof129_audit.py) scores all stationary trials. The [active reissue](../../scripts/continual/field_proof129_replay.py) reconstructs the waiting images, compares the actual paired and consumed marks, then uses the saved numeric stream to reissue each active movement. It checks stages, interruptions, query times, target arithmetic, memory and independent field integration. The [scorer](../../scripts/continual/field_proof129_score.py) checks the original CL2092 controls and all new trajectories. No bus ownership, motor checkpoint, launcher or private data.

Run in the repository root in the [CL1725 environment](../cl1725_preparation_effect/README.md) with the pinned public real-bouncing Git object available locally. The first block checks existing generated files. The second is for a fresh run in a separate checkout with this study's generated .json, .json.gz and timing.html absent. Retain all study plans, sources and earlier dependencies. Never combine a new run's timing-dependent pins with previously generated histories. CPU and wall time samples vary.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c artifacts/cl2129_field_proof/{files,inputs,pilot,shift,second,play,reissue}.sha256
taskset -c 0 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_field_proof129.py
taskset -c 0 .venv/bin/python -m scripts.continual.field_proof129_inputs
taskset -c 0 .venv/bin/python -m scripts.continual.field_proof129_score
taskset -c 0 .venv/bin/python -m scripts.continual.field_proof129_size
taskset -c 0 .venv/bin/python -m scripts.continual.field_proof129_view
```

```sh
taskset -c 0 .venv/bin/python -m scripts.continual.field_proof129_wait
taskset -c 0 .venv/bin/python -m scripts.continual.field_proof129_shift varied striped
taskset -c 0 .venv/bin/python -m scripts.continual.field_proof129_second pilot varied striped
taskset -c 0 .venv/bin/python -m scripts.continual.field_proof129_play 0 1 2 3
taskset -c 0 .venv/bin/python -m scripts.continual.field_proof129_score --record
taskset -c 0 .venv/bin/python -m scripts.continual.field_proof129_view --record
taskset -c 0 .venv/bin/python -m scripts.continual.field_proof129_size 0
taskset -c 0 .venv/bin/python -m scripts.continual.field_proof129_size 2
taskset -c 0 .venv/bin/python -m scripts.continual.field_proof129_size --record
```

Recorded production CPU time was 1,637.11 s for the six waiting comparisons, four responsive histories, their score and viewer, two size repeats and final size audit. This excludes setup, development probes and tests. The [ten tests](../../tests/test_field_proof129.py) also cover unresolved supports, missing frames, processing availability, altered acknowledgments, interruptions, withheld lessons and the viewer warning. Chromium displayed all 160 scene, offer and comparator combinations without script errors or horizontal overflow at 360 px width.
