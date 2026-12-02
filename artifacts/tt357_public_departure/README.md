# TT357 — learn from one actual centered failure

We recovered the centered miss from real cameras, changed the actual face, and measured a signed departure difference. That change lowered the ball, but also made the existing forward-speed shortage worse. The measured one-direction response could not approach the paid launch target, so the learner issued no second update. Neither motion earned a legal near return. [Learned secant and stopped update](update-fit.json)

## The optical information is there

TT355 physically moved 10871/15's touch to 7.8 mm from the blade center. Its ball still landed on its own half. Here a separate stock camera reconstruction reissues every actual signed control of that altered branch. It restores the usual 30 Hz exposures and uses the original selected stereo centroids. Before the physical divergence, all 1,596 joint packets and all 1,596 optical availability flags match the independent TT340 archive, including all 1,456 present full position-and-velocity vectors. Both the original centered and the new pitch-probe sensor replays exactly reproduce their own full physical events, placements and tally. After divergence no prior RGB exists to authenticate. These are recreated measurements from identical physics, not claimed byte-identical historical images. The observer estimates departure only once enough real pre/post photos exist. It does not read the native hit time, ball coordinates or velocity. [Camera reconstruction plan](camera-protocol.json) · [Centered public observations](centered-camera.json.gz) · [Probe public observations](probe-camera.json.gz)

The desired (v_y,v_z) came from a local public median of five earlier genuinely paid and answered stroke observations, one from each distinct release. It was `[+3.815, +3.077]` m/s. It did not come from a native evaluator result, a manually supplied speed or the failed case itself. The one predeclared signed pitch request of −.15 rad was applied around the optically registered attained center. Its translation used only measured joint angles and static own-geometry derivatives, and its changed end rates used the unchanged learned body response. A signed 1D secant would authorize the next request only if the measured response could reduce the paid-target residual by at least .18 m/s. There is no multiaxis model from two observations. [Learning protocol](learning-protocol.json)

| Same exact physical incoming | Actual contact radial offset | Public camera `vy`, `vz` | Native `vy`, `vz`, audit only | Legal own return + powered answer |
|---|---:|---:|---:|---|
| Exact zero adaptation | 7.8 mm | +.978, +4.417 m/s | +1.002, +4.349 m/s | No |
| Requested −.15 rad pitch probe | 42.2 mm | +.737, +3.984 m/s | +.786, +3.936 m/s | No |

The entire zero branch is exact to TT355, including signed controls, encoders, refuge geometry and referee events, with only execution times excluded. Both real branches started from one identical serial copy-on-write prefix. The probe moved the observed actual public pitch by −.058 rad and separated the camera velocity intervals by up to .400 m/s. The physical audit agreed on the direction. The paddle surface at contact also slowed forward by .224 m/s and upward by .324 m/s. Radial offset drifted toward the edge of the usable region despite starting from a centered goal, so this is the observed coupled effect of the particular pitch request, not an isolated derivative with all other attained motion fixed. [Exact zero receipt](zero-actual.json) · [One actual issued probe](probe-actual.json) · [Shared prefix](first-round.json)

This was a useful observed contrast but no usable update. The near-best bounded regularized request was −.0115 rad and only .00052 m/s of predicted residual reduction. No further trial, distinct transfer treatment or fresh release was opened. The previously paid TT355 control was left unmodified. The result rejects this local pitch-only correction on the known centered miss. It does not reject learning changes in real forward paddle drive at an attained inboard contact.

```sh
export PYTHONPATH=.:src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python -m scripts.experimental.tt357_public_departure capture
MUJOCO_GL=disable python -m scripts.experimental.tt357_pitch_learning first
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python -m scripts.experimental.tt357_pitch_learning probe-camera
MUJOCO_GL=disable python -m scripts.experimental.tt357_pitch_learning learn
```
