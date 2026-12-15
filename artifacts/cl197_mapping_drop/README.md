# CL197 · Table experience transferred to all 16 first drops in simulation

[Watch all releases](first-drops.mp4) · [Protocol](PROTOCOL.md) · [Native runner](../../scripts/continual/mapping_drop.py) · [Grader](../../scripts/continual/mapping_drop_score.py) · [Results](results.json) · [Video source](../../scripts/continual/mapping_drop_film.py)

On the first release after 11 simulated table shots, the arm kept the ball going to the two-second cutoff on 16/16 trials. With one prior shot, it reached the cutoff on four. With no correction, it reached none. The first flight drifted less on every paired release than without the correction. A separate previously calibrated visual player had **lower median drift** and matched all 16 survivals.

| Wrist correction | Median first drift, mm | Median rise, mm | Verified flights summed | Active at 2 s |
|---|---:|---:|---:|---:|
| None | 75.7 | 136.2 | 23 | 0 |
| One table shot | 67.0 | 136.0 | 37 | 4 |
| 11 table shots, wins only | 25.3 | 138.5 | 67 | 11 |
| 11 table shots, faults only | 81.1 | 125.1 | 29 | 2 |
| 11 table shots, both | 21.2 | 144.8 | 86 | 16 |
| Earlier CL141 visual calibration | 16.8 | 144.7 | 84 | 16 |
| Extra measured stroke on this racket | 20.0 | 142.9 | 71 | 13 |

**What transferred.** The [CL194 learner](../cl194_visual_mapping/README.md) observed public outcomes from chosen table actions and updated seven probabilities for how blade appearance relates to wrist correction. It already had a table motor, a neutral prediction model from 87 practice arrivals and passive wrist images. The 11 shots are the additional calibration experience across six launches. The new racket was seen through a single wrist image at release. [CL196](../cl196_mapping_games/README.md) supplies the gripper reference and converts the apparent blade angle to a coordinate. The gain distribution then sets a continuous joint correction. The same designed CL070 bounce motor operates in every condition, with learning locked and no bounce practice. The test demonstrates transfer of calibration. It does not establish acquisition of a new motion or identification of the new physics.

**What changed.** The 16 fresh releases cover eight racket twists and two simultaneous changes in gravity, ball and paddle mass, motor gain, drag, friction, damping and actuator delay. All methods saw identical initial observations per release. The controller used a simulated gripper-mounted 124° wrist RGB camera and joint feedback. One view lacked usable gripper edges and used the raw blade-angle fallback. With full experience the ball was visible before first contact in all 16 releases, although it was missing from 65 of 1,920 control frames. The extra measured-stroke control uses separate CL174 and CL183 opening observations from the same grip and had a usable fifth packet in 13/16. It uses zero on the others.

**Checks and limits.** Panel A and B met the registered drift and survival gates separately. The full mapping had lower drift than one shot on 15/16 releases, wins alone on 8/16, prior calibration on 6/16 and same-grip measurement on 7/16. All 112 trials earned at least one verified apex. The full runs recorded five or six verified flights each, censored at two seconds. The simulation used ideal colors and a fixed mount. No hardware was operated. Rechecking table decisions after the drop verifies isolation of frozen memory. Active learning interference was not tested. Each release has a different predetermined history. The small sample does not characterize arbitrary histories or real drops.

The 112 native trials cost 390.51 worker CPU seconds including loading. Every trial was reissued from the wrist observations and encoders, then replayed in a second world with a simultaneous-contact audit. The scorer uses the existing first-flight readout in millimeters. A duplicate unit conversion in the summary was corrected before publication and a regression test now checks it. For reconstruction use `PYTHONPATH=.:src`, `MUJOCO_GL=egl` and one numerical and rendering thread per worker. Run `python -m scripts.continual.mapping_drop SLOT` for slots 0 through 3, then `python -m scripts.continual.mapping_drop_score`. For video run `python -m scripts.continual.mapping_drop_film TEMP_DIR SLOT` for the same slots, then without SLOT to join. Rendering verifies original wrist RGB hashes, commands, final motor memory and native event tapes.
