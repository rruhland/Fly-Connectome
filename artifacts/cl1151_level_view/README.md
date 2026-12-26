# Check whether camera tilt could explain a missed ball

[Read-only tool](../../scripts/continual/level_view.py) · [Protocol](PROTOCOL.md) · [Verification](../../scripts/continual/level_view_score.py) · [Results](results.json) · [Tests](../../tests/test_blade_roll.py)

From the repository root with Python, NumPy and OpenCV, try a [simulated still](../cl1143_held_view/examples/side-3.png).

```sh
python -m scripts.continual.level_view artifacts/cl1143_held_view/examples/side-3.png
```

The original image shows both the ball and the blade. Their centers appear too far apart horizontally. The tilt preview at −10.7° puts the ball above the paddle and recovers both edges. A single still cannot show stability.

To inspect your own saved captures locally, choose one to ten consecutive side images with the ball held still. Supply raw 640 × 480 color JPEG, PNG or BMP images ordered by filename. The wrist view is optional. Add `--json` for coordinates and counts.

```sh
python -m scripts.continual.level_view path/to/side --wrist path/to/wrist
```

- The first side image needs a visible dark paddle face and red rim. The ball detector expects orange. The tool checks the original images and repeats the same checks after an in-memory rotation limited to ±15°. It leaves files and settings unchanged. No camera or motor access.
- If alignment improves, inspect the camera mounting and paddle tilt. This is a possible explanation of apparent misalignment. The angle also depends on perspective and arm posture. Do not apply it as a physical adjustment or infer a safe release.
- If both views show poor alignment, check centering and visibility. Repeated frames cannot establish a steady reference. The optional gripper view gets one left rotation internally and a separate ball check. There is no synchronization, release, identity or hand clearance check.

## CL1151 verification

Verified the [CL1143](../cl1143_held_view/README.md) file digests and original reports on all 80 simulated images. Four of eight ten-frame sequences warned about projection, from two geometries on two backgrounds. Both geometries passed the framing checks after rotation on both walls. In the light-wall [CL1150](../cl1150_first_view/README.md) simulation these two offers activated and only one produced a lift. A third geometry still failed to activate despite clear framing. No physical imagery or wrist stream was available for validation.

For all 40 light-wall captures the full tracker reproduced recorded ball and paddle centers including missing detections. The standalone tool uses the simpler single-image detector. It missed one ball the full tracker recovered in the first frame of setup 3. This comparison covers centers and the four tenth-frame edge decisions. Radius estimates can differ between the standalone and controller pipelines.

Regenerate the CL1142 stills locally, then run `python -m scripts.continual.level_view_score`. Use `--folder` for an alternate parent of the eight view folders. Verification 2.86 Python CPU seconds.
