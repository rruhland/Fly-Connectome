# CL2084 · Separating a moving hand from a moving blade

**A ball track cannot identify where the compliance is.** In 32,792 paired simulations, motion behind the wrist encoder and motion confined to the tool gave identical ball and blade scores when the blade pose was the same. The camera attached to the gripper saw different things. This makes the two hypotheses useful for testing an observer. No new response passed the [comparison](PROTOCOL.md) against both historical and rigid controls. No physical calibration or setting change.

[Practice component](../../scripts/continual/blade_clock84.hpp) · [Camera geometry](../../scripts/continual/blade_clock84.py) · [Replay](../../scripts/continual/blade_clock84_replay.py) · [Measurement checks](../../scripts/continual/blade_clock84_audit.py) · [Ball results](optical.json) · [View results](views.json)

## Which movements fit this arm?

Use observed shoulder, elbow and wrist pitch from the public [Desk 65 extract](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65). Rerun the [CL2048](../cl2048_desk_fit/README.md) comparison at the same timing, with three optical samples for initial flight. All six original measures match exactly on 4,099 settings × eight activations. For each model pick the lowest average cost on 51–54 among those same settings and freeze for 55–58. They vary image age, scale, tilt, spin and contact. The old tool index is ignored when replacing the response. These are familiar development recordings. No model sees independent blade positions, synchronized contact times or actual grip deflection.

| Simulated response | Fit ID | Earlier cost | Later cost | Later matches | Later second low error, ms | Later cost at fixed #553 |
|---|---:|---:|---:|---:|---:|---:|
| Original two modes | 553 | .840 | 1.121 | 3 | 34.2 | 1.121 |
| Rigid | 3524 | .854 | .858 | 3 | 21.9 | 1.253 |
| Desk shift | 2873 | .849 | 1.002 | 2 | 30.0 | 1.154 |
| Desk pitch | 2873 | .823 | .998 | 3 | 30.0 | 1.152 |
| Mild external stress | 832 | .921 | 1.351 | 1 | 41.3 | 1.076 |
| Strong external stress | 1576 | .801 | 1.274 | 2 | 40.0 | 1.015 |
| Blade only | 1576 | .801 | 1.274 | 2 | 40.0 | 1.015 |

Cost adds mean clipped absolute error in held ball radii to mean low-time discrepancy divided by 40 ms. A joint match requires all considered frames supported, horizontal and vertical mean errors each ≤1 radius and each low within 40 ms. No model at its selected setting matched 55. Desk shift additionally lost 58, mild lost 56 and 57, strong lost 57. Rigid beat the original by 23% without losing a match. The apparent preference reverses when keeping the eight prior settings fixed. Strong beat rigid on cost on all eight including #553, but #3524 was outside that shortlist. Age, spin, static angle, scale and contact materially affect the conclusion. Do not choose a physical law from these rankings.

## What a camera could distinguish

Use 174 actual table-frame times with reported blade presence and sufficient measured support. **The following pixels are simulated.** Interpolate the resolved base motion at the irregular joint times. Use the [desk pinhole lenses](../../scripts/continual/desk_cameras.py), five shutter samples over 26 ms, a 40 ms exposure age and ±10 ms alternatives. Pose the wrist lens rigidly on the gripper. Use those table clocks for both synthetic views to compare the geometry. Actual wrist exposures are asynchronous and have no synchronized blade coordinates here. A chord measures the vertical separation in the image of two face points 100 mm apart along the handle axis.

* Desk shift and desk pitch have exactly equal center positions. On the side their chord differs by over a pixel on 23 frames, 13 when the comparison may choose the closest of three ages per frame. The wrist sees different relative motion in these two models.
* Strong and blade-only have exactly equal face motion, including orientation. In the shared case the wrist camera moves with the face. In the blade-only case the wrist center mark shifts relative to the camera. Median difference 6.83 px and over one pixel on 163 frames, 142 allowing the three ages. In contrast rigid and strong give identical wrist center marks because the blade stays fixed relative to that lens in both cases. A stationary room landmark distinguishes their wrist views on 137 frames after allowing the three ages.
* Of neighboring sightings up to 65 ms apart, 31 pairs span retained pitch targets across all the tested exposure windows. Four pairs in 51–53 also have equal bracketing pitch readings. Desk pitch predicts .49–1.04 px vertical changes on those four, strong .006–2.97 px and rigid zero. There are no such pairs on 55–58. Pan, roll, sub-count motion, registration, optical noise and hidden support remain unresolved. None of the projected geometric differences establishes detector accuracy or settling.

**Measure the local surface.** Follow the vertical movement of the blade center relative to fixed room features, its slope from two edge points, and the ball's position relative to that blade at the same exposure. Compare the gripper view of a fixed background with the blade moving inside that view. Joint readings alone miss motion shared by the hand and camera. For control, the needed effects are normal velocity at the observed ball offset, actual local angle and subsequent change in ball velocity conditioned on the incoming flight. Learn the effective change and its uncertainty without treating an inferred steering gain as a measured orientation. Only delivered observations can be available to a learner. All reconstructions here are retrospective.

## Why weak steering need not imply weak rotation

A synthetic thin-shell collision uses a 1.10 m/s downward ball and .12 m/s upward face. The same contact-center geometry is compatible with 2° and 4° tilt. At 2°, restitution .670 and incoming spin +2.13 rad/s give a sideways impulse per unit mass of −.0711 m/s. At 4°, restitution .672 and spin −4.63 rad/s give −.1419 normal contribution but +.0709 tangential. Both cases are inside the .19 friction cone. Both send the ball out at the same −.0711 sideways and +.9349 upward, to numerical precision. Their spins remain distinguishable given a spin sensor. The flight model omits aerodynamic spin effects. A single outgoing translation cannot choose between these causes. [Numerical witness](views.json).

## Practice models and limits

* The physical [Desk 58 check](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk58/README.md) reported 24.5 px rise, 11.3 px undershoot and 11.8 px recovery over 96 ms. [CL711](../cl711_desk_cameras/README.md) gives one interpretation at 3.12 Hz with decay 4.826/s. Desk shift and pitch each use a .33 share, the sum of gains in [CL2061](../../scripts/continual/flex_read61.py) tool D. A share is assumed. The earlier [Desk 45](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk45/README.md) apparent rotation gain came from hand-guided sweeps. It cannot validate rapid powered tilt.
* [Another SO-101](https://github.com/FelixW1020/so101-ball-balance/blob/958fc697e3af354c5699354dfa547c72b1baa4a7/NOTEBOOK.md#L307-L343) reported optical motion around 3–3.8 Hz and damping ratios .10–.07 with different mounting. The mild and strong cases combine these endpoints with .67 and .93 participation and a .220 m pivot. These are linear stress approximations. That project later reported [direction-dependent behavior](https://github.com/FelixW1020/so101-ball-balance/blob/958fc697e3af354c5699354dfa547c72b1baa4a7/NOTEBOOK.md#L359-L373) and [uncertain tilt effectiveness](https://github.com/FelixW1020/so101-ball-balance/blob/958fc697e3af354c5699354dfa547c72b1baa4a7/NOTEBOOK.md#L511-L521). Its code was neither copied nor run. Camera attachment is an explicit alternative, not inferred from the ball.
* A synthetic 4.6 Hz rotation of amplitude 1.76° about the pivot for 1 s, followed by a 500 ms hold, leaves 8.54 mm total center travel on both Desk versions. Peak normal speeds in the hold at −50, 0, +50 mm are 51/51/51 mm/s with translation and 39/51/62 with rotation. Strong resonates to 6.37° relative tilt and 82.5 mm cumulative center travel during the hold. This severe case lacks asymmetric limits and is unsuitable as a typical prediction. The input is an imposed measured angle with an abrupt stop, independent of servo response. On the recorded paths strong relative tilt peaked at 3.49°.
* In the hinge approximation displacement in the horizontal world y direction includes normal deflection times the normal's y component and a shorter projected lever along the face. In the synthetic Desk probe these contributions peaked separately at .115 and .038 mm. Neither equals image y. The image includes depth, slope and camera movement.

Use one `blade84::Clock` per trajectory. Call `advance(spec, resolved_vertical_speed_m_s, dt_s)` after encoder response. Replace previous flex modes. No second delay or added wave. In the original local axes shift the center by `along * Y + normal * Z`, then rotate the frame about X by `angle` radians. Apply the same transform to the gripper frame only when `attached` is true. Use this pose for exposure integration and local contact. Continue during held targets. The model assumes constant base speed over each interval and rejects displacement reaching half the lever. Neither the true velocity nor internal state is an observation.

## Reproduction

Use the repository root, the same pinned public git objects and the Linux [CL2079 environment](../cl2079_wrist_clock/README.md). The adapter extends pinned local replay source in memory at compile time. It verifies the original comparison before evaluating alternatives. No historical file changes. Existing outputs are compared byte for byte.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 1 .venv/bin/python -m scripts.continual.blade_clock84_replay
taskset -c 1 .venv/bin/python -m scripts.continual.blade_clock84_audit
taskset -c 1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_blade_clock84.py
sha256sum -c artifacts/cl2084_blade_clock/files.sha256
```

[13 tests](../../tests/test_blade_clock84.py) passed including independent impulse convolution and agreement between the contact and optical transforms. Full replay and measurement checks twice used 55.964 parent-process CPU seconds excluding compilers, inspection and tests. [Decision](decision.csv) · [Files](files.sha256).
