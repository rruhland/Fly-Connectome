# CL938 · There was more room away from the usual interception plane

[Protocol](PROTOCOL.md) · [Calculation](../../scripts/continual/reach_margin.py) · [Results](results.json) · [Tests](../../tests/test_reach_margin.py)

Use the recorded CL917 state for each of 123 high cues. Integrate the isolated incoming ball with native dynamics and no arm, taking available post-bounce samples through y = −1.82 m. Verify against the instrumented pre-contact ball positions in CL937. An initial check mixed clocks starting from the cue and from first inward observation. After subtracting the logged prefix length and one integration step, all 202 positions agreed within 1.5 × 10⁻¹² m.

**Geometry.** With TT1065's learned coefficients, let the shoulder orbit the pan axis and give the proximal links their full straight length in any direction. The last longitudinal link lies in the racket plane. Allow its smaller offsets to contribute their full length both in that plane and perpendicular to it. Allow another 26 mm of perpendicular separation. Pythagoras then bounds how much distance remains in the plane even with these freedoms. Subtract the maximum in-plane length of the last link and offsets. The remaining nonnegative distance is a lower bound on the projected radius in this model. No measured contact violated it. The smallest difference was still 29 mm. The learned kinematics are approximate and the relaxation can be loose.

| Group | Count | Median bound at nearest sample to y = −1.53 m | Median minimum over track |
|---|---:|---:|---:|
| CL937 high | 7 | 61.1 mm | 33.0 mm |
| All high faults | 14 | 57.5 mm | 5.3 mm |
| All high wins | 109 | 0 mm | 0 mm |

Every sampled track had a minimum below 55 mm, also with 5 mm extra slack. For six of seven CL937 high cases this minimum occurred at y between −1.212 and −1.084 m, 7.4 to 11.2 cycles before the forecast plane time. The other one was near −1.756 m. A lower bound near zero allows the possibility of a central hit. Actual speed, joint limits, timing, clearance and departure remain open. [CL925](../cl925_early_reach/README.md) found little benefit from expanding time alone in the approximate flight fit.

Run `python -m scripts.continual.reach_margin`. Recorded CPU 10.31 s.
