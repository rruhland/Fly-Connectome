# CL1954 · Camera timing can decide whether the arm sees a fall

**Changing camera phase by 16 ms took a strict optical cue from 12 of 12 comparisons to zero.** This happened in both the fast projection and the full JPEG detector. Even in the favorable phase, none of the cues left the 67 ms that the elbow took to show sustained movement in the median [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) activation. Keep timing variation in training and check movements with the actual detector. No physical trial or command.

## Where the time went

[Plan](FEEDBACK.md) · [Matched frames](pairs.json.gz) · [Cue check](cues.json). Reuse three CL1938 incoming motions under two ball responses, each seen from two camera mounts. These are twelve comparisons on six fixed motion tapes. The tapes start one read into descent. Hold the initial pose and ball stationary for a simulated 400 ms before starting each tape. Give the [CL1955 observer](../../scripts/continual/field_vision.py) only the measured blade reference, completed mark batches and read times through the next 500 ms.

| Camera arrival schedule | Single-view descent | Strict cue | Strict cue with ≥67 ms remaining | Reported rise, JPEG / proxy |
|---|---:|---:|---:|---:|
| Independent jitter and long intervals | 12 | 6 | 0 | 6 / 6 |
| Fixed 32 ms, phase A | 12 | 12 | 0 | 12 / 11 |
| Same, shifted by 16 ms | 12 | 0 | 0 | 0 / 0 |
| Every fourth side ball hidden, each schedule | 12 | 0 | 0 | 0 / 0 |

The two camera modes matched strict presence and timing within one read, including shared misses. Phase A starts side arrivals 2 ms into warmup and wrist 8 ms later. Phase B starts at 18 and 26 ms. Strict cues left 16.7–40.3 ms to the first simulated impact, median 28.3 ms. The earlier single-view test left a median 61.7 ms and at least 67 ms in 4/12 comparisons. These are opportunities, not physical response guarantees. No strict cues occurred on the stationary holds. A carried ball or an unrelated object can produce misleading motion. No cue authorizes movement.

## Fast approximation and full images

[Original plan](PROTOCOL.md) · [Results](summary.json) · [Saved frames](frames.json.gz) · [Timings](timing.json). On each 30 Hz court read use the latest dense geometry at or before the sampled exposures. Both cameras have independent clocks and processing delays. A miss in the physics model never directly hides the ball. The frame contains registered side marks and the nearest processed wrist exposure within the CL1952 window. A missing mark remains missing and a paired wrist frame can repeat. No simulator contact, velocity, phase, release identity or seed reaches a public frame. A 3D point is unavailable.

The full mode uses [CL711 optics](../../scripts/continual/desk_cameras.py), the existing [R8 image operators](../../scripts/continual/desk_marks.py), 11 shutter samples, 640 × 480 raw JPEG and the rotated 480 × 640 wrist view. The proxy uses three exposure samples for a perspective sphere and the top disk silhouette, 0.3 pixel noise and a configurable apparent size response. The wrist is attached to the moving blade basis with modeled mount deflection. The initial blade reference is the median of at least three detected warmup ellipses, otherwise missing.

| Paired result on moving tapes | Ordinary mount | Changed mount |
|---|---:|---:|
| Post-warmup side frames | 354 | 354 |
| Common ball marks, extra proxy marks, missed by proxy | 163, 4, 0 | 169, 4, 0 |
| Median side ball error in pixels | .45 | .42 |
| Median face error in pixels | 1.06 | .79 |
| Median wrist error in pixels | .63 | .65 |
| Side ball availability agreement including shared absences | 98.9% | 98.9% |

All warmup registrations succeeded. Both views passed the median screen, but one face disagreed by 35.3 pixels. Each mount also had two extra proxy face marks and two extra wrist marks. Both models detected all three marks on 59 stationary frames per mount. Rendering is synthetic and excludes fingers, clutter, arbitrary backgrounds and realistic lighting extremes.

On CPU 1, median wall time per post-warmup tick was **.149 ms proxy and 31.01 ms JPEG**, with 0 and 308 of 826 ticks over 33.3 ms. Median startup 1.96 and 363 ms. Verification under a different load gave .241 and 36.95 ms per tick. These times exclude the motor and court. Simulated delivery schedules stay fixed regardless of computation time.

## Where the archive disagrees

Desk 65 has 225 side slots. The median host period was 32.01 ms with 19 of 217 gaps over 40 ms. The simulation median was 32.02 ms. Median host-to-read delay was 14.85 ms recorded and 23.13 ms simulated. Simulated midpoint-to-read adds an assumed 40 ms, giving 63.13 ms median. True exposure ages are unknown.

Fit the positive decline of the observed vertical gap in held radii over a normalized 31 ms to excess apparent radius. On attempts 51–54 the coefficient was .19633. On 20 early pairs in 55–58 absolute radius ratio error fell from .291 at constant size to .103. All four large slots were flagged with one extra on 56. Four of eight training slots and four of six later slots outside the early window were missed. **Neither renderer reproduced the >1.45 enlargement on shared marks of the simulated trajectories.** Removing the proxy size response brings its radius error against JPEG from .137 to .023 on the ordinary mount. Use the size effect as a separate stress, without interpreting it as measured camera physics.

## Inputs to the trained rate functions

[One-step comparison](feedback.json.gz) · [Code](../../scripts/continual/field_cameras_feedback.py). On 96 fresh passive simulation starts, compare two frozen CL1956 readouts at the first eligible reference sample. Use the delayed training pinhole on matching exposure times as an evaluator, without its random scale or noise. No proposal was issued. Compare mean absolute differences per joint after rounding. Derive gap from side face y minus ball y and speed from successive latest distinct stamps. The blade scale is 76 mm divided by held projected major radius. The ball scale uses 20 mm divided by held ball radius.

| Features | Gap error, mm | Speed error, m/s | Desk counts | Quick counts |
|---|---:|---:|---:|---:|
| Blade scale | 1.77 | .038 | .122 | .108 |
| Blade plus 6 mm center offset | 4.23 | .038 | .194 | .104 |
| Blade with half-interval gravity correction | 1.77 | .164 | .552 | .198 |
| Blade using read spacing | 1.77 | .098 | .271 | .184 |
| Ball scale | 11.00 | .054 | .260 | .302 |
| Ball plus 6 mm center offset | 5.14 | .054 | .153 | .212 |

Blade scale without an offset is a starting comparison for this lens. It matched the reference threshold read on 87/96 starts, seven earlier and two later. At least one rounded rate still differed on 30 desk and 21 quick samples. This screen does not measure an active controller, retention or performance after a remount.

## Offline use

```python
from scripts.continual.field_cameras import Cameras

pair = Cameras(seed=7, mode="proxy")  # or "mjpg"
held_frames = pair.step(court.start[lane])
blade = pair.blade
# For each subsequent simulated read, pass this lane's 22 dense samples.
frames = pair.step(dense[lane])
```

Use a new pair for each lane. The initial batch can include several earlier exposures. Only the blade and public frames belong in an observation. To remove proxy enlargement supply `side=dataclasses.replace(SIDE, closing=0.)`. See the [camera options](../../scripts/continual/field_cameras.py). No hardware access or controller integration is provided.

The initial table-tennis snapshot was 77915331ab61688befa362bd1ccab896e7c7dc11. CL1952 and CL1953 were finalized at 19bac871a. Reports pin the actual dependencies, including the CL1955 and CL1956 inputs used in the supplement. Python 3.12.14, NumPy 2.5.4 and OpenCV 4.12.0. The 22 camera tests passed, as did all 45 together with CL1950. Both camera modes, independent phase comparisons, all readout comparisons and cue records reproduced. Timed CPU about 143.59 seconds including verification, preliminary checks and both test suites, excluding exploratory inspection. At repository root the default commands compare in memory.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c artifacts/cl1954_field_cameras/files.sha256
for module in score pairs feedback cues
do
  taskset -c 1 .venv/bin/python -m "scripts.continual.field_cameras_$module"
done
taskset -c 1 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_field_cameras.py tests/test_measured_mirror.py
```
