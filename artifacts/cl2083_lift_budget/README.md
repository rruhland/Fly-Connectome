# CL2083 · A shortage of upward speed on repeated soft impacts

**At the current simulated limits, even an ideal repeated pitch movement is short of the speed needed to restore a 5–7 cm hop on a softer ball.** A measured change of reference is limited here to eight counts and a change of rate to four at 30 Hz. The result applies to these conservative simulation assumptions. The physical recorder includes larger commands, especially at the start. It cannot establish the cause of failure or rule out useful repeated returns with different joint coordination, moving impact heights or a different loading profile. No change to settings.

### Steady, centered motion

For a vertical flight of duration T returning to the same height, the incoming speed is gT/2 and the peak rise is gT²/8. If the apparent restitution is e, an upward paddle velocity of (gT/2)(1−e)/(1+e) restores the ball speed. At a 5 Hz rhythm and restitution .65 this takes .208 m/s. Four [familiar desk interpretations](../cl2048_desk_fit/README.md) have constant restitution .613 to .648. The other four have velocity-dependent rebound and can be livelier on gentle taps. No unique value has been measured.

For each period, form a reference that maximizes upward center speed over a single read interval in a linear vertical projection of the signed response. At steady state a pitch increment contributes the difference of successive step coefficients at age k times that increment. Choose positive or negative response by its sign. Sum repeated ages modulo the period. For each fixed first increment, retain the best path to each pair of accumulated displacement and final increment. Require zero net displacement and valid acceleration back to the first increment. This gives the exact maximum for that discrete linearized projection. Check absolute travel, acceleration and a smooth approach from rest. The three axes can be optimized independently here.

The table gives m/s under ±10 ms timing error. Choose the phase maximizing the lowest speed over the uncertainty interval after 22 periods. The signed rigid and alternative clock columns use all three pitch joints with full nonlinear geometry. The alternative integrates its own response on 1 ms steps after 18.37 ms from the start of a status request through acknowledgement, a stress case including the read itself. Using only the interval from a sampled observation to acknowledgement gives about 7.60 ms. This replay uses the longer interval, with no extra actuator transient. It receives the same reference, with its best phase estimated separately. The four flexible cases reuse the signed response.

| Hz | Rise mm | Required e=.65 | Required e=.80 | Linear optimum | Signed rigid | Alternative clock | Four flexible |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6.00 | 34 | .173 | .091 | .041 | .041 | .010 | .016–.027 |
| 5.00 | 49 | .208 | .109 | .059 | .059 | .044 | .029–.044 |
| 4.29 | 67 | .243 | .127 | .089 | .089 | .074 | .048–.100 |
| 3.75 | 87 | .277 | .145 | .147 | .146 | .119 | .082–.175 |
| 3.33 | 110 | .312 | .163 | .176 | .176 | .161 | .118–.217 |
| 3.00 | 136 | .347 | .182 | .196 | .196 | .216 | .120–.216 |

The rigid ideal needs about .886 at 5 Hz and .856 at 4.29 Hz. Near 3.33 Hz the B blade model lowers this threshold to .743, while A raises it to .851. The ten fits omitting one early arm recording at a time give .057–.076 m/s at 4.29 Hz with the alternate rigid clock. Across the two main clocks and five attachments the last two height cycles agreed within .082 mm. The pitch response on repeated movements remains an extrapolation.

### Limits of the diagnostic

This is one repeatable movement per period, outside the controller. On the real arm the earlier rate responses, mounting, access to a settling interval and effects of impact loading are uncertain. The flexible cases and alternate clock were not reoptimized. This is no bound on transient lifts or the full arm. A first high release can power several subsequent returns while heights decay. A speed sufficient on paper still requires the right phase, approach and centering. Test alternative smooth movements and actual flights before deciding what to train. Keep all settings unchanged.

[Repeated simulation, including individual dense intervals](cycles.npz) · [Mechanical solver](../../scripts/continual/lift_budget83.cpp)

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/lift_budget83.py) · [Tests](../../tests/test_lift_budget83.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.lift_budget83
.venv/bin/python -m pytest -q tests/test_lift_budget83.py
```
