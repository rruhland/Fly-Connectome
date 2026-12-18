# Does table practice help on the first drop?

[Physical trial plan](REAL_TRIAL.md) · [Evaluation design](PROTOCOL.md) · [Pilot scores](pilot.json) · [Cases](../../scripts/continual/first_drop_benchmark.py) · [Simulation](../../scripts/continual/first_drop_sim.py) · [Views](../../scripts/continual/drop_views.py) · [Audit](../../scripts/continual/first_drop_report.py)

**Simulation only.** Restore the [CL413](../cl413_achieved_motion/README.md) joint model from 70 practice motions and the public records of sixteen online table games. Each first release starts from a separate copy. No bounce training during initialization. This benchmark still has a supplied starting posture, flight forecast and desired impact movement from [CL316](../cl316_visible_returns/README.md). The learned component issues five continuous joint rates. It has not invented bouncing or demonstrated safe transfer to hardware.

## What changed

The old two-second test had no losses even with cold motor memory. Here every case has actual rendered 640×480 outside and gripper RGB images sampled together at 30 Hz, current ideal encoders at 60 Hz, and a delay before the image estimate reaches the player. A first centered test with the old detector and paired-only vision delivered zero velocity readings and earned three flights with zero movement. A stationary paddle earned the same three. This led to a [circle fit](../../scripts/continual/drop_silhouette.py) when the white-ball detector fails and a known-size monocular fallback when stereo fails. The pilot uses this revised observer on all arms. The first case has development exposure.

The controller uses public image-derived position and velocity, current joint angles and its own actions. Camera geometry is supplied as calibration. No case identity, physics parameters, release coordinates, contact events, simulator velocity, score or delivered servo targets enter the player. Native events and collision geometry are referee-only. Each record has independent command reissue from logged optical packets and exact native replay with a second contact and clearance audit. The RGB frames are hashed but not regenerated on replay. A three-way terminal collision involving the ball, blade, handle and an additional geometry broke the old handle-only check. The revised audit requires an actual simultaneous non-blade collision with the recorded collider, excludes that unpaid final touch, and checks all previous payments. The failing case was repeated from the same start.

## Camera check

Keep the same controller, white 40 mm ball, compact housing and the same two launches for each geometry. Each run ends at loss or three seconds. The second drop starts 32 mm left of center with outward velocity and all four changes below. The table gives uninterrupted flights starting at the first contact. A star means play reached the time cap. The right view lost the ball on the centered test. The unregistered slip relied on the outside estimate for 179 of 180 frames. Both cameras were used together in 167 of 180 frames with the elevated view.

| Camera observations | Center | Left with all changes | Peak 50 ms elbow speed across both, °/s |
|---|---:|---:|---:|
| Elevated and wrist | 8* | 9* | 55 |
| Left and wrist | 9* | 9* | 167 |
| Right and wrist | 6 | 10* | 196 |
| Shifted wrist and wider view, registered | 9* | 9* | 78 |
| Left and slipped wrist, registration held | 9* | 10* | 163 |
| Outside alone | 9* | 10* | 163 |
| Wrist alone | 9* | 2 | 83 |
| Stationary control | 3 | 2 | — |

The first four geometries beat hold and produced an action before first contact in both cases. The wrist-only player issued its first movement 750 ms into the second drop, after first contact. Use the elevated dual configuration as the first candidate because it required less elbow speed in this comparison. Lens changes simulate optical pose, not a redesigned housing, cabling or its mechanical load. The outside placements are plausible guesses. The wrist uses an optional local rectified calibration. The simulator assumes a calibrated, synchronized pair and a known ball diameter. These 16 trajectories share only two releases. They cannot establish reliability in new scenes or an advantage for two cameras over outside alone.

## Component check

Six seconds, same two rightward/center release conditions crossed with ordinary and changed dynamics. The reference outside lens for this check is the original TT1060 left camera. All assisted controllers use the same goal supplier. The nominal table impact estimate is about 1.90. The generic comparison uses 1.8. Cold keeps the table impact estimate and resets the inverse motor model. Frozen retains the motor without further writes. Fixed uses simple joint feedback.

| Change | Table + writes | Frozen | Cold motor | Generic impact | Fixed | Hold |
|---|---:|---:|---:|---:|---:|---:|
| Center | 18* | 19* | 8* | 17* | 17* | 3 |
| Right | 19* | 18* | 7* | 17* | 17* | 2 |
| Center, all changes | 7 | 20* | 3 | 18* | 18* | 4 |
| Right, all changes | 20* | 20* | 4 | 19* | 18* | 2 |

The cold controller survived both nominal time limits. Its smaller uninterrupted count means a contact failed qualification. Table experience helped relative to cold in these four comparisons. The updated motor lost badly to frozen on one changed release. No reliable advantage for ongoing updates. Since all four changes occurred together, this pilot cannot identify which change made the stored impact or motor response less useful.

## Learning what transfers

The full grid has 16 binary combinations × 5 release directions. The four factors are drive (85% servo gain and 4 solver steps of lag), implement load (125% paddle mass), surface interaction (125% damping parameter and 80% friction), and vision (three control cycles of delay instead of one). Gravity stays terrestrial. Each release is deterministic. Changing the seed alone does not create a different drop. First-drop testing keeps the motor initialization fixed across conditions. For a component, compare the table controller's advantage over the same player without that component, then measure how that advantage changes when exactly one factor flips. This identifies dependencies for investigation without telling the learner the factor identity. It does not assign a unique cause to a memory.

The separate stream gives three attempts per condition across ten blocks. Table and cold retain their own updates. Reset returns to table memory on every drop. Frozen never writes. Score the first, second and third attempts separately and inspect recurrence. Do not mix these attempts with the first-drop score. Neither full panel was run during this software check. A next learning experiment could maintain competing predictions of body motion, visual motion and impact response and let each retain or discount prior experience based on its own errors before updates. Test if the same learner can infer what changed when familiar parts are combined in an unseen way. Compare against retaining or clearing everything and measure later table retention. There is no learned memory classification in this benchmark yet.

## Reproduction

Use the repository's native EGL environment. The optional local JSON contains an accepted 640×480 profile with a gripper-frame optical offset in metres, a 3×3 camera rotation in MuJoCo convention, and a rectified vertical field of view. Raw lens distortion is assumed corrected before tracking. The default without this option is a different, stock simulated wrist lens. Keep personal calibration and raw logs outside the repository. The archived aggregate uses a private wrist profile and therefore cannot be reproduced exactly with the stock lens.

```bash
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1
out=$(mktemp -d)
python -m scripts.continual.first_drop_sim check "$out" --profile "$PROFILE"
for i in 0 1 2 3 4 5 6; do
  python -m scripts.continual.first_drop_sim views "$out" --profile "$PROFILE" --index "$i"
done
python -m scripts.continual.first_drop_report "$out" "$out/report.json"
```

Use separate output folders for `grid` and `stream`. The initial three component cells used revision a9a4d6dff. The fourth and the camera trials use the inclusive terminal contact audit. On this cloud system rendering plus control exceeded the 16.67 ms deadline on at least half of the cycles of each dual-view test. Simulated time continued at a fixed step regardless of compute time. No hardware timing, mounting safety or general learner qualification follows.
