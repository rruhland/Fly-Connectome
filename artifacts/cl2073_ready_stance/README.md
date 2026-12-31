# CL2073 · Learn a better starting posture between releases

**On 144 new projected drops, 36 powered pairs vs 25 with the added memory frozen.** Across the eight desk reconstructions, there were five powered triples versus one frozen and zero with the older player. The five came from just two installations and the median fell from one to zero vs the older player on desk. Use the result as a lead for MJPG and different actuators. No physical claim.

[Mechanical replay](mechanical.json) · [Practice plan](PRACTICE.md) · [Paired experience](training.json) · [Learned parameters](fit.json) · [Transfer plan](TRANSFER.md) · [Public memory](../../scripts/continual/ready_stance73_memory.py)

### What the learner retained

A side camera saw where the ball was going before and after the first supported low point. In 1,440 simulated practice attempts across 48 earlier setups the relationship was approximately 0.61 times the incoming apparent lateral speed plus 7.97 mm/s for each count of a joint posture change. The same count was applied to elbow and wrist. The remaining lateral movement often persisted across releases.

After each attempt with enough images the learner updates separate estimates for the usual incoming motion and the remaining deflection, subtracting its own effect. Both successful and failed attempts can teach these estimates. A direct readout trained with weighted practice outcomes adjusts the next settled posture. The joint control on the moving ball still uses the full [CL2039](../cl2039_response_rate/README.md) updating movement with unchanged camera eligibility and expiry, retaining the same absolute travel and separate local limits. Neither ball dynamics nor contact flags are given to the policy. This uses earlier bouncing practice.

### Outcomes per offered release

Each cell counts one / two / three / four consecutive powered lifts starting at the second physical contact. Require simultaneous 45 mm rise and clearance, upward face speed over 50 mm/s and a valid interval. Include all waits. The new simulated setups vary optics, actuator response, flights and drop bias. The earlier desk reconstructions share eight underlying releases.

| Posture | New 24 × 6 | Earlier desk 8 × 8 |
|---|---:|---:|
| Learned, updating | 83 / 36 / 8 / 3 | 31 / 9 / 5 / 0 |
| Learned, first update only | 81 / 33 / 8 / 0 | 31 / 8 / 3 / 0 |
| Learned, writes disabled | 72 / 25 / 3 / 0 | 31 / 6 / 1 / 0 |
| Reversed residual | 67 / 22 / 2 / 0 | 29 / 5 / 0 / 0 |
| Original neutral | 77 / 28 / 3 / 0 | 36 / 7 / 0 / 0 |
| Fixed −8 from earlier replay | 78 / 29 / 7 / 1 | 35 / 9 / 3 / 0 |

On the new installations the learner gained 12 pairs and displaced one vs freezing posture. Dropping the strongest room leaves eight additional pairs. Against the older motor those numbers are nine gained, one displaced, six net after omission. Continuing after the first usable lesson was worth three pairs, two after omission. The best run was six vs three for frozen and the earlier learner. No arm reached eight. At 50 mm, carry had 28 pairs vs 18 frozen and 21 earlier. Subsequent apparent lateral speed fell to .119 m/s in magnitude vs .155 frozen and .147 earlier. Which drops can be measured depends on the arm.

On first exposure, the new learned prior opened on 16/24 with five pairs, vs 15/24 and four for neutral. On desk it started with five openings in eight vs eight in eight and one pair at neutral. Overall it activated on 52/64 desk drops vs 54 at neutral. The new prior uses +3 counts before the first release. One fixed setting found using desk outcomes matched the new pair count and exceeded its total awards on those same launches, 47 vs 45. No conclusion about which fit describes the real arm.

### Mechanics and costs

The exploratory [79 settings](mechanical.json) replayed the earlier commands until the original expiry, subject to the same absolute rate and braking limits. One posture reached 11 pairs from seven. A different posture per setup reached at most 12 pairs, but up to 36 third contacts after an opening vs 25 at a common setting. The feedback tests above re-rendered both views with the changed posture instead of continuing an old command sequence. No frame or release is re-centered with the starting arm.

The controller's preparation reference uses bounded feedback from rest with a maximum of three counts per update and two counts change in rate. Mean cost on new rooms was 132 ms of commands and 7.1 counts of displacement, excluding return to the original rest and settlement. World-space geometry was checked against a physically simulated move to the same posture. Only the settled beginning was used for the next offer. A separate authorized empty interval and full recovery are assumptions. A supported ball or an operator's hand can still fool the research detector.

Measured jerk per speed was 357 vs 343 frozen and 351 at neutral on the new rooms. Rapid reversals rose to 4.83/s vs 4.20 and 4.52. Mean held travel fell to 10.78 counts vs 13.46 and 12.67. On desk, carry was 378, 3.61/s and 7.02 counts vs 371, 3.65/s and 9.24 at neutral. Higher reversal rates need attention.

Every one of 74,880 public observations was reissued with memory checked after each offer. The earlier desk history matched at neutral. An initial training run stopped when a stationary translated pose yielded 1.35 × 10⁻¹⁴ counts vs an exact zero in an inherited relative comparison. Repeated from the beginning using an absolute tolerance of 10⁻¹⁰ for stationary, unissued readings with identical full trajectory replay. CPU totals exclude that stopped prefix.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/ready_stance73.py) · [Tests](../../tests/test_ready_stance73.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.ready_stance73_bank
taskset -c 0 .venv/bin/python -m scripts.continual.ready_stance73_acquire
taskset -c 0 .venv/bin/python -m scripts.continual.ready_stance73_fit
taskset -c 0 .venv/bin/python -m scripts.continual.ready_stance73_panel desk
taskset -c 0 .venv/bin/python -m scripts.continual.ready_stance73_panel novel
taskset -c 0 .venv/bin/python -m scripts.continual.ready_stance73_score
.venv/bin/python -m pytest -q tests/test_ready_stance73.py
```
