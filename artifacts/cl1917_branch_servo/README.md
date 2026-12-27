# CL1917 · Revising a strike during the incoming flight

The new feedback returned both reserved shots that [CL1912](../cl1912_forked_intercept/README.md) lost. The rear save required more than the initial optical estimate under this controller. The same feedback lost both previously studied changes. Timing alone saved one of those. **Keep this as practice evidence.** Four variations of one recovery cannot establish broader coverage or a streak improvement.

[Plan](PROTOCOL.md) · [Additional control](TIMING.md) · [Exchanges](exchanges.json.gz) · [Timing control](timing.json.gz) · [Audit](results.json) · [Checksums](files.sha256)

## What changed

Use CL1912 start 4 follow-up 3. Both 20 mm changes had already been inspected. The side choice held on both but every prior command had stayed identical until the attempted strike. Reserve 15 mm outward requests on both sides before scoring. Run each shot from serve in the responsive simulator through immediate award or fault, retaining the earlier public actions through the same recovery. Each physical change acts on the opponent's requested target. The labels front and rear refer to the practiced strike relative to the shoulder.

Keep the shared preparation and CL1912 lookup. From the two practice histories estimate contact by nearest approach of measured paddle and tracked ball. Fit a first-order response per joint on all six CL1912 reference and encoder histories with ridge sufficient statistics. The [player](../../scripts/continual/branch_servo.py) receives only assisted tracking, five encoders and their references. It uses the previously calibrated arm, practice records and public limits. It has no new per-shot fit, access to the request, native state, contact grade or simulator. The experiment relies on existing practiced movements and one selected recovery.

On every eligible incoming packet, predict arrival near the practiced depth using CL223 flight and a local correction from its reference plane. Smooth the **change** in lateral position, height and time relative to the practiced forecast at this read. Adjust playback speed, allowing a maximum phase change of 0.35 tick per tick. Compare measured and issued displacement with practice at the current phase. Predict which part of the measured lag will remain at impact. Map remaining error through the calibrated arm tangent, reducing the cost of moving along the ball path. A damped inverse penalizes changes to the face and fixes saturated joints in turn. Limit added rate and rate change, then issue just one command with the original 0.8 cap. Taper the correction before impact. The bounds on acceleration apply to the added rate in reference space only.

The design draws on two author-maintained sources. [Drake's differential inverse kinematics](https://github.com/RobotLocomotion/drake/blob/master/multibody/inverse_kinematics/differential_inverse_kinematics.h#L299-L329) explains direction-preserving task speed under joint, rate and acceleration constraints. Here the damped bounded approximation can change direction. [Ruckig's update loop](https://github.com/pantor/ruckig/blob/main/README.md#L87-L98) describes recalculation from changed state, and its [tracking discussion](https://github.com/pantor/ruckig/blob/main/README.md#L253-L255) explains anticipating a moving target to compensate for delay. Neither library runs here. Reviewed file blob IDs were `80933f36f120b308401234944dc84d12e37f8462` and `6407ef603bbb99e311571de4489f2c3c7dd0e4c5` respectively.

## Four changed incoming shots

All incoming shots were legal. The first public difference from the practiced shot and the selected direction both occurred 40 reads into the recovery. The full servo changed its first command at 40 or 41. Both practiced wins replayed exactly. Values below are immediate legal returns. Bounce shift is horizontal distance from the practiced bounce.

| Request | Bounce shift | CL1912 | Full | First only | Timing | Timing first | Reverse | Future |
|---|---:|---|---|---|---|---|---|---|
| 20 mm inward front | 76 mm | Miss | Own half | Own half | Miss | Miss | Miss | Own half |
| 20 mm inward rear | 32 mm | Own half | Own half | Own half | Win | Own half | Floor | Own half |
| 15 mm outward front | 431 mm | Own half | Win | Win | Win | Win | Out | Win |
| 15 mm outward rear | 220 mm | Miss | Win | Miss | Miss | Miss | Miss | Win |

First only freezes the first incoming change estimate but retains encoder feedback. Timing updates phase without adding a position command. Timing first withholds later optics in that variant, an exploratory control added after two timing saves. Reverse flips the signed differences. Future gives the full controller the last matched optical difference from the unchanged run at the outset **for diagnosis only**. All controls use the same recovery, camera, physics and opponent requests.

- On the reserved rear shot the initial time change saturated at +7 ticks and revised to +4.27. The final estimate of lateral change was −163 mm. The actual racket center at contact moved 148 mm left and 129 mm forward from practice, lowering by 44 mm. Contact at offset 76 was 27 mm from the racket center. Full and first-only actions diverged at offset 41. The updated controller covered the shot even with the height change limited to −60 mm. The projection from observed impact in the audit estimates −99 mm at practiced depth. This projection is local and approximate.
- On the previously studied inward rear shot the first timing estimate was +4.33 ticks. Updating it to +3.37 covered the measured +3.28 change. Timing alone won at 49 mm radius. Adding position feedback brought contact closer to center at 38 mm but reduced forward and upward exit speeds from 2.82 and 3.41 to 2.73 and 3.22 m/s. The shot landed short. The inward front reached contact at 49 mm radius after a prior miss. Its revised lateral estimate was within 2 mm of the retrospective projection, but the actual racket moved just 89 mm left for a 124 mm change. That return also landed short.
- The new observations contain useful information before the deadline. More accurate timing and contact by themselves do not guarantee drive. Even the future diagnostic lost both previously studied changes. A next test should choose a physical tolerance for leaving the position command alone before scoring new offers, and measure exit speed as well as contact. No single tested policy won three of the four changes.

## Verification

The [audit](../../scripts/continual/branch_servo_score.py) independently reissued all 3,413 commands over 32 responsive exchanges and checked receipts, incoming events, and earlier controls against CL1912. Across 131 inbound packet calls on changed shots the full policy took median 0.44 ms, 95th percentile 1.03 ms and maximum 2.37 ms of thread CPU during replay on core 2. This excludes sensing and practice and gives no live timing guarantee. No complete games, sealed tests, hardware or player changes.

Use the checkout containing CL1912. Verify from the repository root. Regenerate in a separate checkout retaining just the two plans in this artifact directory. Timings change hashes. About 288.18 CPU seconds including scoring and six tests, excluding brief inspections.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1917_branch_servo/files.sha256
# Regeneration only
for part in exchange timing score
do
  taskset -c 2 .venv/bin/python -m "scripts.continual.branch_servo_$part"
done
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_branch_servo.py
```
