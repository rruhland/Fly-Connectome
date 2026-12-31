# CL2090 · Learn from where the arm actually settled

**Online correction gained 17 pairs and 16 triples in unfamiliar simulations. It failed the desk transfer.** The new memory starts at neutral and learns the three pitch offsets from earlier observed deflections, joint measurements and confirmed references. Each simulated preparation starts from the original independent Ready reference. There is no action before the first release. The per-read [CL2039 player](../cl2039_response_rate/README.md) and its own updates remain active in all groups.

### Training and new installations

The [practice bank](../../scripts/continual/measured_posture90_bank.py) varies actuator, flex, grip, lag, camera placement, motion blur proxy, noise, missed detections, release, spin and bounce. Practice comprised 64 rooms × 11 postures × 4 ordered offers. All ten fixed displacements individually lost to neutral. A measured count of shoulder, elbow and wrist displacement corresponded to .00438, .00448 and .00392 m/s of apparent horizontal deflection, after removing the incoming movement and within-room mean. Residual RMS 27.9 apparent mm/s vs 29.5 using the request. [Fit](fit.json) from 2,549 usable turns and 1,900 history states. The learned posture map uses the achieved motion on the better training trajectories, then compensates for the way the arm falls short. At inference no candidate is tested. A valid optical turn, including a miss later in the attempt, is usable as soon as that offer ends.

Locked [transfer](TRANSFER.md) used six new releases per installation across 32 new installations. The older measured-response families contributed to practice. Some versions of the fitted movement model and attachment were held out. There were 169 activations in each of the first six controls, including 168 updates under full carry. Count powered openings / pairs / triples / four at 45 mm, requiring simultaneous rise and clearance and upward speed over .05 m/s, starting on physical contact two. The all-offer denominator includes waits.

| Posture | One | Two | Three | Four | Two at 50 mm | Total at 45 mm |
|---|---:|---:|---:|---:|---:|---:|
| Update measured displacement and shortfall | 147 | 79 | 43 | 10 | 73 | 284 |
| Neutral | 140 | 62 | 27 | 10 | 55 | 242 |
| First usable lesson only | 146 | 74 | 38 | 11 | 70 | 274 |
| Reverse residual direction | 122 | 41 | 24 | 13 | 37 | 216 |
| Treat request as achieved | 146 | 73 | 44 | 13 | 69 | 284 |
| Measure, omit shortfall compensation | 146 | 73 | 43 | 13 | 68 | 283 |
| Earlier [CL2073](../cl2073_ready_stance/README.md) | 144 | 65 | 32 | 11 | 62 | 259 |

* Against neutral there were 20 gained and three displaced pairs. Removing the best installation left +13. After the first release, the counts by attempt number were 12, 14, 15, 16, 13 vs 9, 10, 12, 14, 8. On first attempts both earned 9/32 pairs and 22/32 openings. The first usable lesson did most of the work. Continued updates gained six and displaced one pair compared with that first lesson. Removing the best room left +3.
* Compensation gained six pairs with zero displaced vs each of the two weaker measurement controls. Compared with using just the request, the total was tied and three fewer reached four. Normalized jerk increased 445 → 458 and rapid turns 6.35 → 6.97/s vs neutral. Travel over the first half second in hold decreased 14.27 → 12.80 nominal counts. Slow simulated preparation before each offer adds motion on top of those in-offer metrics. It assumes an independently cleared path, confirmation and simulated settling.

### Historical desk challenge

Same eight reconstructed releases and eight physical interpretations, 64 offers per row. These four simulation panels share the same underlying releases. Compared to [CL2087](../cl2087_joint_clock/README.md), the wrist now supplies the latest eligible mark or miss. The new player lost two to six openings vs neutral on **every** response. Reject it for the desk. The new-installation gain merits retaining the learning mechanism for future controls.

| Arm response | Updating | Neutral | First lesson | CL2073 |
|---|---:|---:|---:|---:|
| Signed | 33 / 11 / 3 | 35 / 7 / 0 | 32 / 12 / 4 | 31 / 10 / 5 |
| Velocity retained | 37 / 10 / 4 | 41 / 11 / 3 | 36 / 9 / 4 | 35 / 13 / 4 |
| Extra delay | 35 / 9 / 1 | 41 / 8 / 2 | 36 / 9 / 0 | 35 / 8 / 3 |
| Moving lens with tilting grip | 36 / 0 / 0 | 39 / 1 / 0 | 35 / 0 / 0 | 34 / 2 / 0 |

[All 188,160 actions](../../scripts/continual/measured_posture90_score.py) were reissued from public inputs with memory and grades checked. Costs in the summary cover timed practice, fitting, rollout and checks. Simulated fixed 30 Hz reads, projection estimates and independent new objects at Ready each time. No return path, native hand clearance, live motor control, physical qualification or high-cost image escalation here.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/measured_posture90.py) · [Tests](../../tests/test_measured_posture90.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.measured_posture90_bank 0 1
taskset -c 0 .venv/bin/python -m scripts.continual.measured_posture90_fit
taskset -c 0 .venv/bin/python -m scripts.continual.measured_posture90_panel new-0 new-16 signed coupled delayed shared
taskset -c 0 .venv/bin/python -m scripts.continual.measured_posture90_score
.venv/bin/python -m pytest -q tests/test_measured_posture90.py
```
