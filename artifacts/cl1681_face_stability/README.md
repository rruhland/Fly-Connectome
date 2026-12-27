# CL1681 · Lower predicted paddle rotation, little room to improve

**Keep the original bank.** Across 93 development cues the edited movements reduced the predicted angle swept by the paddle normal every time. The median fell only **2.17%**, from 4.288° to 4.195°, below the required 20%. The response model also failed a separate check against recorded arm motion. No new simulator trials or game scores.

[Protocol](PROTOCOL.md) · [Relabeling](../../scripts/continual/face_stability.py) · [Scoring](../../scripts/continual/face_stability_score.py) · [Edits](edits.npz) · [Results](results.json) · [Tests](../../tests/test_face_stability.py) · [Hashes](files.sha256)

## Protect contact while changing movement

[CL1673](../cl1673_pan_disturbance/README.md) found that a brief disturbance can reverse a full-game advantage. This screen asks if a similar surface orientation and speed can be presented over a range of possible impact times. It cannot identify what caused the earlier sensitivity. [CL1516](../cl1516_drive_margin/README.md) aimed for greater drive along an ideal direction and filtered the axes separately. Here the complete decoded motion including stops and tracking enters the calculation. The high-speed flight [trajectory sampler](https://github.com/uzh-rpg/agile_autonomy/blob/main/data_generation/traj_sampler/src/traj_sampler.cpp#L467-L504) of [Loquercio et al.](https://doi.org/10.1126/scirobotics.abg5810) checks the trajectory again after fitting and resampling. We apply that principle both to training examples and to the movement retrieved after blending.

- Reconstruct all 277 [CL908](../cl908_intercept_memory/README.md) reference and forecast pairs, each with its seven augmented siblings. Verify the exact 2,216 keys. Preserve the teacher assistance, keys and clock, changing only stored displacements and terminal rates. The arm still reads the [same direct decoder](../../scripts/continual/intercept_memory.py) with 32 neighbors. No physics search, extra feedback or backpropagation at execution.
- Refit the [CL1501](../../scripts/continual/velocity_window.py) eight-tap per-axis response on 8,208 prior public reference and encoder windows. Start with zero pending movement at the cue. Accumulate predicted joint increments, estimate the blade from the [TT1065 optical body](../../scripts/experimental/tt1065_rotary_transfer.py), then compare normals one 60 Hz interval before and after the fractional meet. Use rotation and center velocity to estimate normal surface speed at a fixed spatial point from the public ball forecast. This is a geometric surrogate.
- Make one regularized local correction that preserves predicted meeting angles for all five joints and surface speed to first order. Bound both signs together after decoding. All 2,216 required scaling down. The training median angle changed from 4.256° to 4.199°. Store edits in CL908 slot order.
- Evaluate the initial readout once at all [CL510](../cl510_rolling_cuts/README.md) public cues from CL486, excluding later optical revisions. The 24 launch IDs were disjoint from 77 movement practice and 25 response-fit launch IDs. Reproduced all 93 CL908 baseline tape hashes. No simulation state needed.

## Results after blending

Medians over all cues. Protected requires a change from original of at most 1 mm in blade center and .03 m/s in normal surface speed at the central read. The reversed control negates the stored edit. Clipping can break symmetry in actual writes.

| Predicted response | Median normal turn | Center shift, mm | Absolute speed shift, m/s | Protected / 93 |
|---|---:|---:|---:|---:|
| Fitted, original | 4.288° | 0 | 0 | 93 |
| Fitted, edited | 4.195° | .014 | .00106 | 93 |
| Fitted, reversed | 4.345° | .012 | .00063 | 93 |
| Rigid, original | 7.223° | 0 | 0 | 93 |
| Rigid, edited | 7.146° | 2.272 | .00777 | 8 |
| Rigid, reversed | 7.339° | 2.270 | .00700 | 8 |

On the fitted model the edit beat both controls in 92 cases. Maximum center and speed shifts were .210 mm and .00373 m/s. Median peak surface-speed change from center to either adjacent read fell from .0999 to .0993 m/s. No rate ceiling was reached. Median squared-command energy ratio was 1.011.

## Checks after the locked screen

**Training limits.** [Plan](CAPACITY.md) · [Linear programs](../../scripts/continual/face_stability_capacity.py) · [Data](capacity.json). Doubling each accepted change violated the .05 normalized command-change cap alone on 1,684 examples. Give every training row its best linear direction under just the six protected quantities and the rate-change cap. All 2,216 programs solved. The optimistic median falls to 4.075°, a 4.24% reduction. Only 15 could reach 20% individually. This bound applies to the local linear map on these training examples. Other movement families and nonlinear changes remain open.

**Recorded motion.** [Code](../../scripts/continual/face_stability_calibration.py) · [Data](calibration.json). Feed the 93 actually recorded CL486 reference histories into the same two models. At the public camera clock compare predicted geometry with geometry from measured joint positions. Median center errors were **46.00 mm fitted and 8.05 mm rigid**. Median absolute errors in normal turn were 1.969° and .600°. These recorded movements differ from the proposed CL908 movements. Contacts and recovery may affect them. The filter weights sum to .880–.951 across axes, so integrating increments can accumulate a position bias. Tiny modeled shifts cannot establish true protection. Before retraining, test prediction of delivered differences on recorded paired interventions and bound accumulated drift.

## Reproduction and cost

Run from the repository root. Regenerate only in a disposable checkout with the four generated data files absent. Relabeling and scoring used 5.55 CPU seconds, capacity 11.15, the recorded check 1.30 and final tests 1.48. Including preliminary imports, inspections and an earlier six-test run, total timed work was 30.18 CPU seconds.

```sh
export PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c artifacts/cl1681_face_stability/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_face_stability.py
# Regeneration only
taskset -c 3 .venv/bin/python -m scripts.continual.face_stability_score
taskset -c 3 .venv/bin/python -m scripts.continual.face_stability_capacity
taskset -c 3 .venv/bin/python -m scripts.continual.face_stability_calibration
```
