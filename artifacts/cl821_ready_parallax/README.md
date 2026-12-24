# CL821 · Ordinary travel into Ready did not reliably reveal camera tilt

[Protocol](PROTOCOL.md) · [Estimator and rendering](../../scripts/continual/ready_parallax.py) · [Marks and scores](results.json) · [Tests](../../tests/test_ready_parallax.py)

**Do not apply this correction.** All eight first encounters with a room started stationary. The later adjustments were small, with median nominal transverse motion 12.41 mm and median detected travel 12.00 pixels across moving examples. The estimate produced seven errors above 3°. Leaving the paddle uncorrected never produced an error larger than 2.5° here.

| CL807 bank preparation | Used / total | No correction MAE | Raw tilt MAE | Travel-corrected MAE |
|---|---:|---:|---:|---:|
| All, including four waits | 24 / 44 | 1.70° | 5.00° | 1.62° |
| First encounter per room | 0 / 8 | 1.88° | 4.99° | 1.88° |
| Moving | 24 / 33 | 1.82° | 5.28° | 1.70° |
| Accepted only | 24 / 24 | 2.50° | 4.88° | 2.34° |

Use the initial and final empty side views of the [CL807](../cl807_scene_ready/README.md) preparations with the existing room, roll, exposure age, camera gain, prior movement, blade flex and body response. The five initial face angle measurements agree with the original records. Use the final pre-write encoder reading at approximately −.533 s and the last five image stamps through −.542 s. These occur during a long hold at the end of each adjustment. Absent visibility or motion gives zero correction. Later movement depended on older flights. No new movement was issued. This cannot test an arbitrary starting joint pose.

The arm base is assumed level and the fixed camera roughly side-on. Map nominal encoder displacement to forward and negative vertical coordinates. Estimate the signed rotation into the observed face-center displacement. Remove it from the apparent initial ellipse angle. This assumes weak perspective, correct arm geometry and a stable relation between the projected face center and the detected ellipse center. Offset between the gripper and true paddle center, perspective, timing and subpixel detection errors could bias it. The trials lack an independent view of the wrist mount.

## A wrist-camera negative control

Use [CL806](../cl806_static_ambiguity/README.md)'s two opposing grip angles and move the rigid camera with the **gripper**. Rotate the extrinsics about the moving gripper origin in gripper coordinates. Under rigid motion with no external reference, the difference between the projected upper rim coordinates stayed below 4 × 10⁻¹³ pixels. A wrist view of the blade alone cannot resolve this pair. Applying the stationary transformation about the initial world origin during movement would have introduced a spurious 2.53 pixel median maximum difference among moving records. CL806 used that transform only at rest. The fixed side view separated the two configurations by a median maximum of 1.29 pixels. Translating 25 mm along the ambiguity axis preserved both projected views between hypotheses. These are comparisons of corresponding projected points before noise. The separate tilt estimates above used actual simulated images.

[Chen et al., EasyHeC](https://arxiv.org/abs/2305.01191) sum the pixel variance of rendered masks across calibration hypotheses when [ranking candidate arm poses](https://github.com/ootts/EasyHeC/blob/bc9771cbc1137e450cd0f33d5bac0fcaf0f1015b/easyhec/modeling/models/rb_solve/space_explorer.py#L163-L175). The relevant lesson is to check whether the observations can distinguish the hypotheses before learning a correction. Here the poses are already determined by ordinary use. No pose search, differentiable fitting or calibration sweep. [OpenCV's Tsai implementation](https://github.com/opencv/opencv/blob/4.x/modules/calib3d/src/calibration_handeye.cpp#L305-L320) discards small rotations in its own hand-eye problem. Its threshold is specific to that method.

About 8.72 Python CPU seconds excluding the batched nominal kinematics call. Use CL807 environment.

```sh
python -m scripts.continual.ready_parallax
python -m pytest -q tests/test_ready_parallax.py
```
