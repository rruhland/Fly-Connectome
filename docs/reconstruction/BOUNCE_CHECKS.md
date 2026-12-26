# SO-101 bounce setup review

These checks work from saved files on the `table-tennis` branch. They have no motor or camera connection. They cannot authorize a drop, motion or stop. The research player still needs simulation work before an attended trial.

## Check the two views

Use Python 3.12 with NumPy and OpenCV from the repository root. The example is one simulated image per camera. It shows how a wrist view can see the ball while the external detector loses it.

```sh
python -m scripts.continual.held_frame artifacts/cl1189_held_frame/118403-side.png artifacts/cl1189_held_frame/118403-wrist.png
```

[External image](../../artifacts/cl1189_held_frame/118403-side.png) · [Gripper image in camera orientation](../../artifacts/cl1189_held_frame/118403-wrist.png)

For saved pictures of your setup, put each camera's consecutive images in its own folder. Use original 640 × 480 JPEG, PNG or BMP stills ordered by filename. Aim for ten distinct images per folder during the same stationary hold. Keep the gripper view in raw orientation. The check rotates it left once. It expects the orange ball and a dark paddle with a red rim.

```sh
python -m scripts.continual.held_frame path/to/side path/to/wrist
```

| What the report shows | What to check in the pictures |
|---|---|
| Only wrist sees the ball | Look for clipping, occlusion or color changes in the external view. Include the hand above the ball and the entire paddle in the same frame. |
| Negative top margin | The side detector lacks space for its hand edge measurement. Framing needs about 1.3 ball radii above the center. |
| Missing edge or alignment | Inspect the contrast around both sides of the fingers and where the ball appears relative to the paddle. Camera angle can shift the apparent center. |
| Duplicate or unstable pictures | Check for repeated frames and blur. A single still can expose clipping but cannot show stability. |

The two folders have no shared timestamps. Both cameras can show the ball yet disagree during its descent. [Framing results](../../artifacts/cl1189_held_frame/README.md) and [height sensitivity](../../artifacts/cl1188_release_span/README.md) explain why the simulations support no single physical drop height.

**Check framing over the full range of expected hand positions.** In [one simulation](../../artifacts/cl1197_side_aim/README.md), giving the side camera more room above the hand recovered 11 of 13 missed starts while keeping all drop heights. It also increased rapid measured turns. The useful check is whether the view contains the entire paddle and the space above the fingers at the same time. Five degrees was a simulated intervention on four specific setups. It is not a calibrated setting for your camera. [Per-drop help](../../artifacts/cl1190_hand_prompt/README.md) changed the flight itself.

## Review a recorded attempt

Use a folder containing [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) format `optical.csv` and `readings.csv`. These commands support `--json` and use the published recordings if the folder argument is omitted and the Git objects exist locally.

```sh
python -m scripts.continual.low_pose path/to/export
python -m scripts.continual.camera_margin path/to/export --lag-ms 40
```

- [Pitch motion](../../artifacts/cl1187_low_pose/README.md) estimates how much the joints moved when the ball looked closest to the face. The target can be several degrees ahead of the arm. Check how much the estimates change under different assumed camera delays.
- [Response time](../../artifacts/cl1162_camera_margin/README.md) asks whether the next visible low left enough time to repeat the initial 5 mm lift. A negative number means a shortfall under those assumptions.
- A question mark means missing evidence. A visible low cannot confirm contact. The published logs cover activations only. They cannot tell us how many releases the arm missed entirely.

## Carry motion experience across saved recordings

Use two chronological, nonoverlapping Desk 65 `readings.csv` exports from the same arm and cadence. A profile stores 24 coefficients, their covariance, update counts and a fingerprint per activation. Keep the exports and profiles local. The examples assume a new destination filename each time.

```sh
python -m scripts.continual.arm_profile earlier/readings.csv --save arm-1.json
python -m scripts.continual.arm_profile later/readings.csv --resume arm-1.json --save arm-2.json
python -m scripts.continual.profile_turns later/readings.csv --resume arm-1.json
```

The last command replays the later file from the **earlier** profile and leaves both profiles unchanged. All commands support `--json`. The model predicts the next encoder change before incorporating it. It clears the command buffer between activations and carries the learned response. Without `--resume` it starts from the varied simulated response fit on table commands. No live player reads the saved file.

- Supply contiguous rows per `id`. Each block starts at zero relative `read_ms` with all three encoder offsets zero. Each row gives the current reading followed by the commanded target. Use degree columns `enc_shoulder_deg`, `enc_elbow_deg`, `enc_wrist_deg` and the same names with `cmd_` in place of `enc_`. Preserve repeated commands and intervals without writes.
- The model uses exchanges as its clock. The published recordings are near 33 ms per read. Check the median interval and keep separate profiles if the cadence or arm changes. Exact whole-activation repeats are rejected even after renaming an ID. Partial overlaps are not detected.
- A turn is two consecutive opposite movements of at least two encoder counts each after rounding. A missed turn while all targets stayed fixed can reveal settling motion hidden by the commanded pose. A quiet report cannot establish stillness. The logs end near the last writes.

[Saved profile results](../../artifacts/cl1194_arm_profile/README.md) show better early forecasts from prior recordings. [Reversal results](../../artifacts/cl1195_profile_turns/README.md) show misses on five of six abrupt shoulder turns including all three on unchanged targets.
