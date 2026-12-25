# CL1006 · Feedback after a moving calibration

[Protocol](PROTOCOL.md) · [Session](../../scripts/continual/camera_carry.py) · [Replay](../../scripts/continual/camera_carry_score.py) · [Results](results.json)

**The learner using past flight measurements preserved every success of the two non-updating calibration controls.** It added six pairs over carrying the first wrist reference and ten over holding the original calibration. Most recent matching measurement edged closest by one pair. [CL1007](../cl1007_view_control/README.md) shows that keeping more views explains much of this result.

All four new simulated sessions began with the same [CL1005](../cl1005_motion_start/README.md) two-direction calibration across policies. Three successful cold pairs in four, 16 active hits. Then two grips crossed with two wrist mounts, a return to the original combination and a held descent. Two drops per combination. The external camera remained fixed in each session, with a different room and perspective between sessions. Body state continued from the previous play through the empty pause and one-second posture adjustment. No later calibration sweep. Reissued the observed control sequences, rebuilt the initial estimate and all later reads, checked wrist admission and labels, simulated the histories independently after divergence and kept all misses.

| Calibration memory | Pairs / 36 later | Through fourth | Active hits | After grip change / 8 | After wrist change / 8 | Immediate repeat / 20 | Mean tilt |
|---|---:|---:|---:|---:|---:|---:|---:|
| Closest usable measurement | 22 | 16 | 90 | 4 | 3 | 15 | .70° |
| Latest usable measurement | 23 | 16 | 91 | 4 | 4 | 15 | .61° |
| Relative to first wrist image | 16 | 11 | 77 | 3 | 2 | 11 | 1.26° |
| Initial posture unchanged | 12 | 10 | 67 | 2 | 2 | 8 | 1.98° |

A pair requires active contacts two and three after the passive opener. Include ongoing play only up to two seconds. The two retrieval rules found a past measured outcome on 32 offers, defaulting to the original calibration on four. The first-image rule could transfer an estimate on 20. On the eight later drops back on the starting combination, including repeats, retrieval gave six pairs vs five for each non-updating rule. Three extra pairs vs first-image transfer remained after dropping the best session. After a failed attempt, closest made seven of ten immediate repeats. Failure subsets differ across branches.

On changes of wrist alone, closest produced 1.47° mean residual tilt vs .57° on grip changes. On immediate repeats after wrist changes it scored eight of eight with .42° residual. This suggests a change of sensor can masquerade as a change of grip. [CL1009](../cl1009_camera_offset/README.md) uses the external reference.

All four missed 100616, 100625, 100629, 100635 and 100642. No early writes or held starts. Three return flags with closest, four latest, five first image and four fixed. Peak 100 ms blade travel 1.49 mm with closest. With closest vs first image over 38.83 matched active seconds, measured turns/s 15.06 vs 14.68, rapid turns/s 2.37 vs 2.39 and median jerk/speed 746 vs 722. Checks passed against both non-updating controls. Insufficient evidence for nearest over latest. Four sessions, assisted clearance, desk geometry, first setup movement, normal within-drop updates and passive opening limit inference. No physical readiness claim.

Use CL1005 dependencies. Run `python -m scripts.continual.native_batch camera_carry 0 1 2 3` and `python -m scripts.continual.camera_carry_score`. Recorded Python CPU 894.17 s excluding Node.
