# CL070 · A wrist action from table tennis kept the ball up on the first drop

[Watch four matched examples](paired.mp4) · [Protocol](PROTOCOL.md) · [Controller and replay](../../scripts/continual/first_roll.py) · [Scoring](../../scripts/continual/first_roll_score.py) · [All results](results.json) · [Table learning](../cl069_relative_action/README.md)

**All eight corrected releases survived four seconds. All eight uncorrected and all eight reversed releases ended after one verified flight.** Freezing the online bounce estimates also kept all eight corrected releases alive. The prior action helped immediately. The short window gives no evidence that continuing to adapt was necessary here.

| Dynamics case | Racket twist | Table correction | No correction | Reversed | Correction with updates frozen |
|---|---:|---:|---:|---:|---:|
| 1 | +6.88° | 11+ | 1 | 1 | 11+ |
| 1 | −6.88° | 11+ | 1 | 1 | 11+ |
| 2 | +6.88° | 12+ | 1 | 1 | 12+ |
| 2 | −6.88° | 12+ | 1 | 1 | 12+ |
| 3 | +6.88° | 11+ | 1 | 1 | 11+ |
| 3 | −6.88° | 11+ | 1 | 1 | 11+ |
| 4 | +6.88° | 12+ | 1 | 1 | 12+ |
| 4 | −6.88° | 12+ | 1 | 1 | 12+ |

Plus signs indicate active play at cutoff. Both zero-twist checks issued exactly the unchanged commands and reached 11+ and 12+. Each pair shares a single release and combined change of gravity, ball and paddle mass, drag and actuator gains. There are four distinct starts. All uncorrected and reversed failures were drops within 0.79 seconds. Corrected first rises were 89.65 to 177.68 mm with a 120 mm target. The corrected adaptive controller produced different commands from frozen in all eight twisted cases.

## What crossed the task boundary

On the first 384 × 288 wrist RGB frame the arm retrieves the visual group of the blade through paired images at two table grip lengths. Its choice of wrist roll offset comes from 261 chosen table movements with their legal awards and failures. It applies that same offset through the joint reference of a previously designed oscillator. The real encoder angle remains the input to camera calibration. The arm receives no twist, dynamics or alternative awards. The camera is mounted on the simulated gripper and its nominal pose, lens, ball size and release posture are supplied. Each trial starts with zero prior bounce updates.

Both signs of the 0.12 rad twist and neutral mount were familiar at the table. The simulator changed grip length from 92 to 98 mm and used fresh combined dynamics. The 104 mm grip appeared only in paired table renderings. The supplied oscillator, existing survey, earlier arm model, action choices and coordinate transform matter. This shows reuse of a particular learned action in a different task. It does not establish that the arm acquired bouncing from table play alone or that the statistical learner beats simpler calibration. An independent count per group tied the shared model on the original full practice schedule. Unseen twists, other racket shapes, lens errors, slip and physical transfer remain open.

## Verification

All 6,440 command entries across 40 receipts were reconstructed from public histories. Every distinct tape ran through independent native replay with CAD clearance and flight checks. Zero-action duplicates on the two neutral releases reuse the identical replay. The smallest modeled blade to gripper group separation was 2.49 mm. No hardware was operated. Simulation and verification in the runner took 270.12 CPU seconds, excluding scoring and video.

The first implementation of the frozen comparison aborted when the inherited response estimate changed despite setting the online flag to false. Replaying the first case showed the rebound estimate changing from 0.800 to 0.808 on tick index 24. The corrected control locks the estimates within every call. We repeated the identical seeds and checked that the twelve completed records from the interrupted run were unchanged. Those earlier partial runs used at least 116 additional CPU seconds and received no separate credit. CL006 and CL017–018 used a different static path and their archived final estimates stayed fixed.

The film shows one twist per profile, alternating signs. Each display re-renders and verifies the RGB stream hash and all actions. The upper view and ball marker are spectator aids. The lower frame is the controller's wrist input. The last image holds after loss and for 0.8 seconds at each cutoff.

## Reproduction

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional full native regeneration changes timing metadata
# for i in 0 1 2 3; do .venv/bin/python -m scripts.continual.first_roll "$i" & done
# wait
.venv/bin/python -m scripts.continual.first_roll_score
.venv/bin/python -m pytest -q tests/test_first_roll.py
for i in 0 1 2 3; do .venv/bin/python -m scripts.continual.first_roll_film "$i" & done
wait
printf "file '/tmp/cl070-%s.mp4'\n" 0 1 2 3 >/tmp/cl070-files
ffmpeg -y -loglevel error -f concat -safe 0 -i /tmp/cl070-files -c copy -movflags +faststart artifacts/cl070_first_roll/paired.mp4
```
