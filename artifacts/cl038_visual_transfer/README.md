# CL038 · Camera calibration carried from table tennis to a wrist-only drop

[Watch all four releases](paired.mp4) · [Protocol](PROTOCOL.md) · [Runner](../../scripts/continual/visual_transfer.py) · [Scoring](../../scripts/continual/visual_score.py) · [Results](results.json) · [Table observations](../cl037_self_view/README.md)

**Do not promote the eight-frame calibration as an advantage from earlier experience.** Three releases reached ten consecutive verified flights. We required two additional successes over the original survey, and observed one. Recalibration from the first wrist image at release reached ten on all four. It still used the nominal racket template learned from the table. This experiment cannot isolate the value of the template itself.

| Case | Original survey | Eight table images | Release image | Exact angle for diagnosis |
|---|---:|---:|---:|---:|
| 1 | 7 drop | 2 rim or underside | 11+ | 5 drop |
| 2 | 12+ | 12+ | 12+ | 12+ |
| 3 | 11 drop | 12+ | 12+ | 12+ |
| 4 | 2 drop | 11+ | 11+ | 11+ |
| At least ten | 2/4 | 3/4 | 4/4 | 3/4 |
| Losses within four seconds | 3 | 1 | 0 | 1 |

A plus means the control window ended with the ball still in play. Counts come from independently verified consecutive flights. Case numbers are slot plus one. Median absolute error of the first rise relative to 120 mm was 16.1, 22.2, 27.4 and 27.7 mm respectively. A smaller rise error or a better camera estimate did not consistently predict endurance. In case one a 0.18° calibration error produced two flights, a 0.28° error produced eleven and exact orientation produced five. The cause of that sensitivity remains open. Four paired cases do not establish that the release method is generally superior. Each angle is paired with just one combination of release and new physics.

The wrist camera was the only visual input, with ball detections derived from its RGB. Each method saw the same first image per case. Registration was fixed before the first command. Gravity, tilt and rebound response continued to adapt during each release. The player started with no stored bounce outcomes. The bounce controller and initial timing were designed and studied previously. The transferred state was visual calibration. This tests neither acquisition of bouncing from table movements alone nor real hardware. The optics rotated within a stationary housing. A slipping grip, moving camera center or changed lens could break the method.

Simulation and verification used 187.91 CPU seconds. Each record includes public inputs, direct controls, independent contact checks and final state. The replay re-renders 12 public trials and checks each wrist image stream by digest and each command exactly. The external image, ball marker, angle errors and counts in the film are for the viewer only. The final 0.8 seconds of each case hold the last frame.

## Reproduce

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional native regeneration before scoring
# for i in 0 1 2 3; do .venv/bin/python -m scripts.continual.visual_transfer "$i" & done
# wait
.venv/bin/python -m scripts.continual.visual_score
.venv/bin/python -m pytest -q tests/test_self_view.py tests/test_visual_transfer.py
for i in 0 1 2 3; do .venv/bin/python -m scripts.continual.visual_film "$i" & done
wait
printf "file '/tmp/cl038-%s.mp4'\n" 0 1 2 3 >/tmp/cl038-files
ffmpeg -y -loglevel error -f concat -safe 0 -i /tmp/cl038-files -c copy -movflags +faststart artifacts/cl038_visual_transfer/paired.mp4
```
