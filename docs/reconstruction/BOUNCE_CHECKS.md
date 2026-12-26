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

## Review a recorded attempt

Use a folder containing [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) format `optical.csv` and `readings.csv`. These commands support `--json` and use the published recordings if the folder argument is omitted and the Git objects exist locally.

```sh
python -m scripts.continual.low_pose path/to/export
python -m scripts.continual.camera_margin path/to/export --lag-ms 40
```

- [Pitch motion](../../artifacts/cl1187_low_pose/README.md) estimates how much the joints moved when the ball looked closest to the face. The target can be several degrees ahead of the arm. Check how much the estimates change under different assumed camera delays.
- [Response time](../../artifacts/cl1162_camera_margin/README.md) asks whether the next visible low left enough time to repeat the initial 5 mm lift. A negative number means a shortfall under those assumptions.
- A question mark means missing evidence. A visible low cannot confirm contact. The published logs cover activations only. They cannot tell us how many releases the arm missed entirely.
