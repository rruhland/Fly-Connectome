# CL072 · First drops on new racket mounts between action steps

CL071 transferred a table preference across grips and arm mounts. Freeze the same predictor. Use its continuous inverse on the release image to set the wrist correction, clipping to ±.18 rad without rounding. No bounce practice. Change physical angle again to a value absent from all earlier practice and tests. The camera is the surveyed compact wrist on the gripper and the racket has 98 mm depth. Keep the CL070 oscillator at fixed 50 ms lead and the same controls, including the strict within-call freeze. Check real encoder optics, independent replay and rotated grip clearance on each tape. Record the wrist path for later diagnosis.

Use seeds 31572000 through 31572003. Dynamics multipliers in order are gravity, ball mass, paddle mass, servo gain, drag.

| Twist (rad) | Gravity | Ball | Paddle | Gain | Drag |
|---:|---:|---:|---:|---:|---:|
| +.08 | .93 | 1.09 | 1.21 | .91 | 1.14 |
| −.08 | 1.07 | .91 | 1.16 | .87 | .85 |
| +.16 | 1.09 | .95 | 1.28 | 1.02 | 1.16 |
| −.16 | .92 | 1.13 | .97 | .94 | .90 |

Compare scaled with adaptation, scaled frozen, nearest CL069 correction with adaptation, no correction with adaptation, and the true angle with adaptation as a calibration reference for diagnosis only. Reuse identical roles when the actual commands must coincide. Stop at the first physical loss or 720 ticks per release. No reattempts. Count consecutive independently verified flights, first-rise error from 120 mm, actual loss types, action estimates, ≥10, ≥30 and survival at cutoff. Preserve both signs and report errors even if the exact correction fails. These four tests confound angle and release with physics, so they cannot isolate any one change.

Advance the scaled correction if it earns ten flights on at least three of four with at least two more tens than unchanged, and within one of exact. Credit scaling over nearest only if at least two more tens without fewer thirties. Credit continuing adaptation during the drop only with at least two more thirties vs frozen without fewer tens. Treat this as a short pilot. If short, diagnose first loss before additional tests, do not tune angles on these inputs. Separate the benefit of the earlier learned action from online adaptation in a supplied skill. No hardware claims.
