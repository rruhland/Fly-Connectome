# TT355 — move the earned face toward the real incoming ball

The updated controller turned one 74 mm rim contact into an **8 mm inboard contact** on exactly the same real ordinary incoming. It still lost the point, with a weak high departure that landed on its own half. The second fault stayed at the rim. The known paid control still earned a physical powered answer. [Three measured outcomes](results.json)

TT347 could improve the velocity of a paid donor in joint coordinates, but both adapted ordinary faults still collided near the rim. Here the same public camera packet and same actual previously paid and answered pose/rate goal are used at the same sealed TT347 handoff. Intercept time comes from the future optical trajectory crossing the **moving**, signed front plane implied by the paid motion, not passing its nominal depth. Move the desired blade center toward the ball within that plane. A bounded joint-space solve seeks the corrected center and original normal together. The source joint rate is converted into expected blade center and face-normal motion, then a bounded solve seeks those same world rates at the corrected pose. Require positive approach, credible reduction in radial gap and a plausible face/rate match across the proposed clock and a half-tick timing bracket. The bracket covers alternative times, not two independent images. There is no physical collision or net score in the selection. [Optics-only goal seal](protocol.json) · [Requested movements](targets.json)

This differs from TT288's separate local steering and launch nudges and TT323's early partial joint movement. TT355 asks the frozen learned response controller to attain **one simultaneous terminal pose and signed rate** over 7–11 controls, replanning from measured encoders. It does not use a recorded joint suffix as the movement. Static arm/grasp geometry transforms pose and velocity, but the controller does not see the native ball or use an exact simulator. All three supported assignments use exactly the original measured delivered ball, encoder state and native event prefix. The unchanged TT347 exact baseline roles are reused. Only one centered physical branch was added on each. The unsupported TT347 case 3397 stays outside the intervention and is not replaced. [TT288 comparison](../tt288_attained_face/README.md) · [TT323 comparison](../tt323_partial_feedback/README.md) · [TT347 source](../tt347_departure_rate/README.md)

| Case | Real contact radius, TT347 q+rate → centered q+rate | Real new front-plane radius | Real outgoing y, TT347 → centered | Near score plus powered far answer |
|---|---:|---:|---:|---|
| 10400/11, touched loss | 71.8 → 75.3 mm | 82.4 mm | −1.10 → −3.44 m/s | No |
| 10871/15, touched loss | 74.3 → **7.8 mm** | **10.3 mm** | −.88 → **+1.00 m/s** | No |
| 6723/0, paid control | 36.0 → 33.8 mm | 33.8 mm | +3.66 → +3.57 m/s | Preserved |

The two ordinary losses are distinct. On **10400** the target called for 87 mm of in-plane center motion and a .392 rad shoulder change, from a shoulder initially moving the wrong way. All seven actual shoulder commands hit the favorable rate limit. The realized shaft moved just .132 rad at the deadline and the new blade center at touch was only 10.9 mm from the prior TT347 touch center, compared at their respective actual encounters. The actual moving front crossing occurred 28.5 ms after the optical goal's calculated crossing with its ideal blade. A static feasible paddle pose was not attained in time; there is no evidence of an inboard strike on this ball.

On **10871** the corrected blade center at real touch differed by 88.8 mm from the TT347 branch, and the actual moving front crossing was just 1.4 ms later than the public prospective crossing. But the face normal missed its desired direction by 11.6° and the actual blade center velocity missed its world target by .40 m/s. The ball separated at `[−.33, +1.00, +4.35]` m/s and made its first subsequent bounce at y −.774 m. Neither geometry alone nor the fact that its direction turned forward is a legal return. The static target intentionally preserved the donor's expected world velocity closely (difference .077 m/s), but the **achieved** translated motion did not match the full launch target. The measurements do not separate the latter tracking error from donor launch suitability for this ball.

The three altered branches preserved the exact incoming native prefix and real powered far opponent. Seven, seven, and eleven actual controller clocks differed from TT347 in their active intervals. Native substep blade centers and front crossings, real contact coordinates, separate departure velocities and referee events are stored solely as audit. These three known matched controls provide evidence for actual task-space authority, not a new scoring skill or full-game improvement. [Actual substep and command receipts](actual/)

```sh
export PYTHONPATH=.:src MUJOCO_GL=disable
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt355_centered_departure run
python -m pytest -q tests/test_tt355_centered_departure.py
```
