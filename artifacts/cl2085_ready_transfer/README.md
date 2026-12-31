# CL2085 · Learn from saved Ready drops

[Download ready-transfer.pyz](ready-transfer.pyz) · [Example output](review.json) · [Simulation results](summary.json)

**What changes after one drop?** This offline program learns a correction to the three active pitch movements and a separate proposal for the next starting posture. It uses existing numeric Ready v3 copies. It has no camera, motor, network, launcher or checkpoint interface. It cannot move the arm or certify a release, stop or bounce.

The learner changed the measured joints on 18 of 28 simulated offers versus frozen memory. The number of powered returns stayed the same on every offer. Learning helped predict deflection. **There is no evidence of physical improvement here.**

## Try it without an arm

Put the single program in a private folder. Open a terminal there. Use Python 3.10 or newer. For Linux or macOS replace `py -3` with `python3`.

```powershell
py -3 -I -S -B ready-transfer.pyz demo
```

The two histories use independently simulated cameras and feedback from a common release schedule. Each starts fresh. In the first history the held target stays fixed. In the second, the simulator starts each drop at the prepared reference after a separate assumed settlement. The program verifies every simulated action. The fifth offer in each produces no activation and leaves the earlier memory in place.

For a file example put [001.json](../cl1952_field_receipts/example/001.json), [002.json](../cl1952_field_receipts/example/002.json) and [003.json](../cl1952_field_receipts/example/003.json) beside the program.

```powershell
py -3 -I -S -B ready-transfer.pyz review 001.json 002.json 003.json
py -3 -I -S -B ready-transfer.pyz review 001.json 002.json 003.json --json
```

For local review substitute chronological **copies** from one uninterrupted, unchanged [strict Ready v3](../cl1952_field_receipts/README.md) session. Use the non-demo desk PAN drops with desk1, pause2 and react1. Keep the records and output private. Use simple local filenames with letters, digits, dots, underscores and hyphens. Do not supply directories, links, waiting files, mixed synthetic and local records or different Ready poses. Every run starts fresh. Include earlier drops again in order to reproduce learning. The program prints results and writes nothing. A malformed or overlapping record stops the review without a partial report. The program cannot authenticate the setup or tell whether the camera or grip changed.

### Reading a result

- **Active** counts enabled research proposals. **Different** counts those with a different rounded pitch step when earlier lessons are withheld. Both versions receive identical observations and the same actually issued targets. Logged activation can occur earlier or later. The JSON separates overlap from proposals while the logger was idle.
- **Held** is the observed reference offset. Local reviews keep the first held reference as zero. **Next proposal** is an unexecuted simulation estimate for elbow and wrist together, in nominal counts. Never apply these numbers as hardware settings. A new target would need independent confirmation. The active proposal always uses the observed position.
- **Updates** count accepted lessons in each memory. Movement can continue on a retained target. A skipped drop may have useful earlier observations, but a gap, hold, substitution, late receipt or interruption prevents a commit. Missing paired engagement, overlapping active receipts or a sufficiently supported turn also prevent learning. Insufficient lateral evidence can skip posture learning alone.
- **Prior deflection error** compares the residual predicted before each later drop with the observed residual after removing estimated incoming motion and the effect of the held target. Units are apparent mm/s in the registered side camera. This is a prediction of image motion, with no independent contact or depth information.

In the three synthetic copies the first lesson changes the next posture proposal from +3 to +12 while **the recorded held target remains zero**. The second drop has seven different active steps out of 15. The first occurs on read 22, 700 ms after the initial feedback. Measurements follow the logged target and can include earlier motion.

| Relative change in nominal counts | Shoulder lift | Elbow flex | Wrist flex |
|---|---:|---:|---:|
| Frozen proposal | 8 | 8 | 8 |
| Proposal after one lesson | 3 | 8 | 8 |
| Logged issued target | 7 | 8 | 8 |
| Next encoder change | 1 | 2 | 1 |

On the second drop the residual error was 21.5 vs 201.3 apparent mm/s frozen. The interrupted third copy has two proposals during recorded waiting and adds no lesson. These examples preserve earlier public marks and positions with reconstructed request, timing and write metadata. They are compatibility fixtures. The public Desk 65 CSVs lack the complete numeric exchange and paired wrist contract.

## Transfer checks

The [scalar player](../../scripts/continual/ready_transfer85.py) adds the [CL2039](../cl2039_response_rate/README.md) unconditional feedback to [CL2018](../cl2018_ready_edge/README.md), using side motion for steering. The [CL2073](../cl2073_ready_stance/README.md) readout learns the remaining deflection after accounting for the actual common elbow and wrist offset. The other memory learns a speed-dependent optical rebound curve and estimates signed arm response from differences of measured positions and confirmed references. These are previously trained bouncing skills. No table-only or cold acquisition claim.

The strict reader delivers registered camera marks on the consuming read, then request and receipt. The policy ignores the request and receives each receipt after predicting. The actual target determines the next rate and cancels an unissued steering shift on each affected axis. The logged activation, vertical estimate, checkpoint, private setup, pixel transforms, grade and future outcomes never enter inference. The final feedback has no new action. An ordinary optical expiry can leave a usable prefix. The reviewer conservatively skips even a valid exceptional sample gap outside 16–55 ms. Active exchanges have a 50 ms deadline. A turn can still be hand-supported.

Across 136 prepared and 136 neutral [CL2078](../cl2078_ready_images/README.md) offers, every one of 16,320 actions and engagement decisions matched. Another 5,040 reads matched on the latest-wrist check below, including the frozen control. The [CL2067](../cl2067_ready_flex/README.md) envelope preserves the relative 30 Hz clock, delivered marks and feedback and reconstructs synthetic exchange fields. The prepared simulations have a separate unshifted public reference. They do not log a preparation trajectory. The two local controls compare on the same actual receipts. First freezes each memory after its first usable update. Opposite reverses the sign of the residual used in the posture estimate.

| Earlier MJPG history | Active offers / 136 | Active changes vs frozen | Later lessons | Error carry / first / frozen / opposite, apparent mm/s |
|---|---:|---:|---:|---:|
| Fixed neutral | 121 | 2,158 / 3,770 | 101 | 28.5 / 31.5 / 140.4 / 268.1 |
| Prepared | 120 | 2,244 / 3,952 | 100 | 27.4 / 31.8 / 139.0 / 264.3 |

### What a recorder must preserve

1. [Ready](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready.py#L117-L153) returns to the same target in a separate session. The drop alone has no independent original reference for a changed posture. Treating each changed target as zero altered 687 active proposals on 58 of 136 prepared histories and gave different starting proposals on 99. Future tests of preparation need a dated original held reference, actual preparation receipts, feedback and independent settlement evidence.
2. [DeskFrames](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/desk.py#L169-L217) consumes side stamps after the attempt starts. The simulator gives the first read about 400 ms of held history in a single batch. Withholding side stamps through the first synthetic exchange start cut engagements from 120 to 39 prepared and 121 to 39 neutral. This removes acquisition time. Native Ready normally observes a waiting interval. Retain that entire prefix.
3. Keep original timestamps and consuming reads. The initial scalar port missed two braking actions on one trajectory. Matching the original two-lane sum of the four response coefficients fixed those differences. Even so, translating all clocks to a large synthetic host epoch of 2,592,099.5 seconds plus four seconds per offer changed eight actions across six neutral histories, with unchanged engagement. Tiny precision differences can change an integer braking bound. Exact results above apply to the saved relative clock and tested build.

## Latest wrist challenge

[Ready](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/desk.py#L174-L196) selects the latest eligible wrist frame through the consuming read and side stamp + 50 ms, with less than 65 ms backward separation. A miss on the latest eligible image hides an earlier detection. CL2078 used the closest eligible frame. The [queue](../../scripts/continual/ready_transfer85_queue.py) captures all completed wrist detections and misses before pairing, verifies the old selection, then uses the latest. Saved v3 files already contain the selected pairs. Never try to reconstruct unrecorded wrist images from them.

For another responsive simulation wrap a fresh CL1954 Cameras or CL1965 Render as `Latest(camera)` before the first CL2078 read. The wrapper supplies only the numeric marks and blade. For independent feeds call `DeskQueue().deliver(now, frames, wrist)` on a single persistent instance per offer. Supply new completed registered side frames and all newly completed rotated wrist triples `(stamp, processed, mark_or_None)` in capture order. Use one unchanged camera mode. No camera or arm access is required.

[Four repeated simulated rooms](QUEUE.md) gave 455 changed pairings among 1,952 at neutral, including 305 of 330 first-batch marks. Seven detections became missing. All active start times and commands still matched the earlier nearest-wrist branch for both prepared and neutral. These are familiar releases. Palette, scene registration, supervisor, irregular physical timing and return are outside this experiment.

| Latest wrist, 28 offers each | Waits | One / two / three / four / eight powered | Held travel | Measured rapid turns/s | Measured jerk/speed |
|---|---:|---:|---:|---:|---:|
| Fixed neutral, frozen | 6 | 14 / 4 / 4 / 1 / 0 | 11.39 | 4.11 | 312 |
| Fixed neutral, updating | 6 | 14 / 4 / 4 / 1 / 0 | 9.43 | 4.29 | 340 |
| Prepared, updating | 5 | 13 / 4 / 3 / 1 / 0 | 9.09 | 4.23 | 361 |

Count consecutive simultaneous 45 mm rises and clearances starting from physical contact two, upward face speed above 50 mm/s. Held travel covers 500 ms from expiry in simulated counts. Motion covers the entire two seconds including waits. Speed varies across roles. All 18 neutral first differences changed later encoder feedback from identical observation prefixes. None changed powered length. Adding preparation gained a pair, displaced a pair and lost an opening and a triple. Omitting the best room left one fewer pair. Keep this as a portable reviewer and simulation adapter. Test actual waiting and preparation histories before any transfer claim.

## Reproduction

[Protocol](PROTOCOL.md) · [Queue plan](QUEUE.md) · [Panel](../../scripts/continual/ready_transfer85_panel.py) · [Build](../../scripts/continual/ready_transfer85_build.py) · [Checks](../../tests/test_ready_transfer85.py) · [Hashes](files.sha256)

Use the CL1725 research environment and the pinned Git object for source checks. Only the panel command re-renders the responsive simulations. Both commands compare existing outputs. Add `--record` to create missing outputs in a separate development checkout.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 4 .venv/bin/python -m scripts.continual.ready_transfer85_panel
taskset -c 4 .venv/bin/python -m scripts.continual.ready_transfer85_build
taskset -c 4 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_ready_transfer85.py
sha256sum -c artifacts/cl2085_ready_transfer/files.sha256
```

Linux Python 3.12.14, 17 tests passed. Responsive generation used 258.21 CPU seconds including subprocesses. The isolated build and byte-for-byte verification used 18.85 and 19.98 seconds. Total timed Python work including probes, tests and an early stopped check was about 354 seconds. The first check mistakenly compared the two neutral memories after learning. The corrected check compares the common first trajectory. No Windows execution, private data, hardware, launcher change or live authorization.
