# CL708 · One visible point repaired camera aim and failed with combined changes

[Registered test](PROTOCOL.md) · [Renderer and estimator](../../scripts/continual/ready_bearing.cjs) · [Every offer and waiting trial](results.json)

**Keep a passive correction as a baseline for modest re-aiming only.** With a new view of the stationary paddle center, the system issued a movement on all 48 re-aimed offers and achieved 38 two-hit openings. Stale calibration gave 16 pairs on 25 movements. With added roll and translation the one-bearing method issued a movement on only 8/16 offers despite seeing the ball in both views. Exact registration gave 16/16 movements and 12 pairs.

| Start condition | Old calibration | Pixel offset | Bearing rotation | Exact calibration |
|---|---:|---:|---:|---:|
| Nominal | 13 | 13 | 13 | 13 |
| External re-aimed | 4 | 14 | 13 | 13 |
| Wrist re-aimed | 10 | 12 | 12 | 12 |
| Both re-aimed | 2 | 10 | 13 | 12 |
| Both with added roll and translation | 3 | 5 | 6 | 12 |

Each cell counts two consecutive active strikes per 16 offers, including all misses. The same releases recur across camera changes, four per synthetic body and one per horizontal velocity quadrant. Each method starts from the table donor without prior drops. Under aim changes only, four active hits occurred 8, 28, 29 and 26 times respectively across the 48 offers. One more pair than exact registration is within the variation expected from quantized pixels and different closed-loop trajectories. The assisted comparison gives no theoretical upper bound.

**Prefer the simpler pixel offset for the next comparison.** Both small corrections passed the registered aim-only criteria. Rotation narrowly met the two-pair margin over the offset. The relative advantage reversed for the external-only change. Neither resolves unknown camera position. With the bearing correction, all 48 aim-only runs eventually went off the face and all finished near the initial pose. Those pose scores do not verify a reset.

## What the estimator gets

Six simultaneous views of a stationary blade center, about 200 ms at 30 Hz. Compare the mean observed point with the center expected from the initial table body model, encoders and nominal rig. Apply a constant image offset or the minimum rotation taking the observed ray to the expected ray. Transform only subsequent available observations, including the sixth exposure when the estimate becomes available. Missing marks stay missing. This adds no probe movement. No per-setup ID, pose perturbation or contact enters either correction.

The setup still supplies the nominal wrist-to-gripper placement, fixed camera geometry and intrinsics, a known ready pose, the previously learned paddle model, initial plane, synchronized exposure encoders, and clean point detection of the ball, fingertip and paddle center. No raw images, timestamps from a real detector or unexpected grip changes. The exact diagnostic gets the true new camera extrinsics with the same measurement noise and still uses the measured wrist encoders. The wrist view moves with the arm.

Aim changes were 1–3° in each selected axis. The combined condition added ±6° roll and up to 12 mm translation per camera. Every one-bearing calibration in this experiment collected six pairs. Both ball pixels were present on every rendered frame before the simulated end of flight. On the combined condition, the eight missed starts therefore cannot be explained by absent ball marks. A single bearing leaves twist about that direction unresolved. A shift in camera center can mimic rotation at the reference depth and give a different correction at release height.

## Waiting and safety

For each method we tested 40 non-drop episodes of three seconds each, including stationary holds, slow lowering, two forms of fast carry and a missing finger during carry. No triggers or writes in these 120 simulated seconds. The actual drop panels included a further 40 aggregate seconds waiting per method, with zero early writes. The fingertip measurement is simulated, reliably associated and unobscured except for the explicit missing case. Failure to trigger on real drops is itself a failure. No physical safety conclusion.

## Reproduce and extend

```sh
node scripts/continual/ready_bearing.cjs | diff - artifacts/cl708_ready_bearing/results.json
```

Full V8 calculations rebuilt the table donor and used the [CL703](../cl703_causal_impact/README.md) causal path with [CL705](../cl705_recovery/README.md) proportional recovery. Tests cover bearing alignment, null points, sample count and all offer denominators. The initial summary omitted the aggregate four-hit field. Recomputing it from complete histories and rerunning the full study left every individual offer and negative trial identical. Node file loading and native simulation remain unverified.

Next distinguish camera twist and depth-dependent error using independent, visible tool or body features available at Ready. Check whether each added cue could be detected on an ordinary unmarked racket. Compare against the same one-point offset and a stale setup. Keep realistic rotation, translation, incomplete visibility, hidden grip changes, and the possibility of abstaining. No instructions to drive hardware.
