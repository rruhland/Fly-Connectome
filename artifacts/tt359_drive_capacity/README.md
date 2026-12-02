# TT359 — can late inboard contact gain an independent forward drive?

The unchanged centered motion needed more forward carry. A separate late normal-drive request did not supply it. On the exact 10871/15 ordinary incoming the new blade still contacted only **4.8 mm** from its center, but its outbound ball landed on its own half again. A visibly independent second control coordinate was not acquired. No second update, paid-control treatment or new game was opened. [Optical outcome and stopped update](two-axis-fit.json) · [Actual native probe](probe-actual.json)

## A better objective than a point target

TT357 minimized distance to an average of successful launch velocities. A different ball can still carry legally with higher upward speed. The follow-up fits a simple arc to the already completed stock-selected camera sequence, preserving the independently extracted early optical velocity. The centered and pitch-probe whole runs yielded 28 and 24 usable monotonic departing observations. Their fits had 6.0 and 5.6 mm residuals. The inferred first table-plane crossings were y −.784 and −.961 m. Those are optical continuation readouts, not native bounce targets. The held table/rebound height came from the earlier separate TT353 material observations. This is evidence learned on past real motion, not future imagery at a current decision. [Public arc and capacity ledger](capacity.json)

The observed pitch slope does favor the opposite sign on carry, despite the mean-speed objective preferring zero. Extrapolating it to +.15 rad yields y −.527 m at table height. Even +.24 rad gives y −.361 m and stays short without horizontal drag (−.080 m in that deliberately favorable projection). This is conditional on the locally extrapolated slope, not proof that every steeper stroke fails. The evidence did not justify another physical pitch-only trial.

## Capacity estimate and exactly one new intervention

At the already attained public centered phase, normal blade speed was .887 m/s. Five earlier nearby successfully answered observations had .938–1.426 m/s normal drive, .903–1.237 m/s forward drive and much flatter encoder-derived blade tilt. A constrained seven-control model fit suggested a surrogate 1.35 m/s with 26 mm center and 3.9° normal error. More potential reserve existed from earlier clocks, but all of their tentative bounces left the earlier empirically supported reflection rectangle. The later applied controller cannot consume those earlier speculative labels. [Predeclared public capacity method](protocol.json)

The sole extra physical probe took the original attained native prefix and **the same q endpoint and deadline**. It requested +.30 m/s blade-normal drive, mapped by fixed own kinematics to +.246 m/s after static rate/rail bounds. The body law and native simulator priorities, net and powered opponent are unchanged. It retained the inboard geometry. The real forward and upward ball speeds were +.888/+4.276 m/s, compared with +1.002/+4.349 in the exact preexisting zero. Native measured surface speed changed +.038 m/s forward and +.079 m/s in the realized signed face-normal projection. [Fixed practice rule](drive-protocol.json)

The separate camera replay matched native events and all 1,596 old encoder/availability clocks, including 1,456 exact available optical six-vectors up to handoff. Four actual photos on each side yielded public y/z departure changes `[−.115, −.071]` m/s. The learned departure band really did change. Against the earlier pitch effect, its independent optical component was only .066 m/s. The encoder-derived drive grew just .063 m/s near the optical encounter, below the sealed .12 m/s authority floor, so no joint two-axis update was authorized. [Real camera replay](probe-camera.json.gz)

## Where the extra request disappeared

| Measurement from the same pair | Change in world-forward speed | Change along the branch's signed normal |
|---|---:|---:|
| Kinematic request at the fixed desired endpoint | +.192 m/s | +.246 m/s |
| Learned body response fed the *actual issued* seven controls | +.072 m/s | −.040 m/s |
| Actual measured encoder difference at that deadline, transformed by own FK | +.041 m/s | +.177 m/s |
| Native contact surface at the actual hit, evaluation only | +.038 m/s | +.079 m/s |

The requested world-forward gain already largely disappears at command selection and modeled realization under the seven-clock objective. Actual forward gain is another .030 m/s below rollout. Normal gain is not interchangeable with forward gain, and it varies substantially between the proposed deadline and actual contact. The predictor actually underestimates the change in normal speed while badly overestimating its **absolute** speed. At the fixed deadline it estimates 1.109/1.069 m/s (zero/probe), against actual .486/.663. TT347's independent typical .543 rad/s joint error does not calibrate this state. These two deadline errors were 2.37 and 2.18 rad/s.

Both roles issue the identical maximum favorable shoulder-pan request for the first four clocks, and wrist flex is reference-rate saturated on six of seven. The probe caps wrist roll on all seven clocks. Wrist roll was still moving +2.38/+2.44 rad/s at the deadline even though the target rates were −1.84/−1.52 rad/s. The zero starts at q −.466 rad for a target of −.010 rad and tries to translate and reverse before the same appointment. The audit measures saturation of the normalized reference command and visited rail clocks. It does not measure torque saturation across the whole phase and does not prove a hard actuator ceiling. Some actuators had selectable changes, especially the shoulder-lift reference near its rail, and the two physical solutions changed several early commands. This is mixed evidence for a short reachable motion budget, model miscalibration and command tradeoffs, not an attribution to one failed joint. [Signed command, reference, encoder and observed-rate audit](rate-audit.json)

For a different next mechanism, give generic pre-bounce encoder preparation an explicit **late reversal reserve** for the drive-critical joints. It would prepare a range of attainable signed responses before the height is known, not fit one taught strike or just hurry to the same home. Require evidence of greater measured late authority on two different lateral and height conditions, and preserve normal paid starts. An earlier time on paper or a higher predicted terminal speed is not enough. TT359 does not open that experiment.

```sh
export PYTHONPATH=.:src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
MUJOCO_GL=disable python -m scripts.experimental.tt359_drive_capacity
MUJOCO_GL=disable python -m scripts.experimental.tt359_normal_drive probe
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python -m scripts.experimental.tt359_normal_drive probe-camera
MUJOCO_GL=disable python -m scripts.experimental.tt359_normal_drive fit
MUJOCO_GL=disable python -m scripts.experimental.tt359_rate_audit
```
