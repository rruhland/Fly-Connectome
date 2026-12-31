# CL2078 · Learning a posture from the two rendered cameras

**A small advantage on new setups. Mixed results on the desk.** Learn from visible incoming and deflected motion after each completed activation. On 72 new simulated releases the learned posture gave 40 powered pairs vs 37 with posture frozen. It retained 20 triples vs 18. It matched the earlier neutral player's opening and triple counts. On the desk it gave two triples vs zero at neutral but lost four openings. The one extra desk pair came from a single installation. There is no established physical improvement.

### What the arm saw

Use two 640 × 480 synthetic MJPG streams including a hand, the moving gripper camera, missed detections, elapsed time during exposures and separate delivery schedules. All roles use the updating [CL2039](../cl2039_response_rate/README.md) motor. The write controls change only the [CL2073](../cl2073_ready_stance/README.md) posture memory. The external drop is unchanged. Each offer assumes a settled starting posture after separate preparation. In particular, this does not validate moving while a person holds a ball.

| Posture | New 12 × 6 | Desk 8 × 8 |
|---|---:|---:|
| Updating | 54 / 40 / 20 / 6 | 31 / 9 / 2 / 0 |
| First lesson only | 54 / 38 / 20 / 6 | 32 / 8 / 2 / 0 |
| Fixed learned prior | 51 / 37 / 18 / 7 | 30 / 7 / 1 / 0 |
| Original neutral | 54 / 37 / 20 / 4 | 35 / 8 / 0 / 0 |

Counts are one through four consecutive upward strikes at over 50 mm/s with simultaneous 45 mm rise and clearance starting on physical impact two. Count all offers, including waits. Across the new setups the maximum was five, median two for each method. Updating gained four pairs and displaced one vs fixed posture, seven gained and four displaced vs original neutral. Both advantages fell to one pair when omitting the most favorable setup. Continuing after one lesson gained three pairs and displaced one. At 50 mm updating reached 38 pairs vs 36 frozen and 37 at neutral.

On the desk, the same eight reconstructed drops recur in eight plausible interpretations. The first drop matters. Five of eight opening lifts from the new prior vs eight at original neutral. Before the second offer there is no difference between the three new arms. Two additional waits, four net fewer openings and a median of zero vs one at neutral. The two new triples came from the same interpretation. At 50 mm updating kept nine pairs vs six frozen and five at neutral. At 45 mm the earlier [projected](../cl2073_ready_stance/README.md) five triples fell to two with simulated MJPG. This test does not identify the real camera model or validate calibration.

### Motion

The mean magnitude of the measured apparent outgoing lateral speed on available desk evidence fell from .152 m/s at neutral and .176 fixed to .113 updating. The updates also reduced motion after expiry, 8.30 counts of held travel vs 9.32 at neutral. In 49 matched early windows measured jerk per speed rose from 403 to 413 and rapid turns per second from 9.22 to 10.04. In 66 new matched windows the corresponding changes were 380 to 383 and 9.67 to 10.03. Whole-motion requested jerk per speed on new setups also rose from 599 to 617. Do not credit a smoothness improvement. The prelude accounts for an average .16 s of simulated preparation on desk, excluding settling.

Verified the issuance and retention on all 32,640 public reads. Fully matched the corresponding [CL2049](../cl2049_desk_stress/README.md) neutral records on shared fields. There were 471 distinct full renders across the 544 histories. The age summaries at the start include the held pre-release history delivered on the first read. Do not treat them as exposure delays. Future tests should separate improving deflection from learning a poor starting position and verify the preparation and authorization assumption.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/ready_images78.py) · [Tests](../../tests/test_ready_images78.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.ready_images78 desk
taskset -c 0 .venv/bin/python -m scripts.continual.ready_images78 shift
taskset -c 0 .venv/bin/python -m scripts.continual.ready_images78_score
.venv/bin/python -m pytest -q tests/test_ready_images78.py
```
