# TT283 checks the low miss against the stock arm’s other joint configurations

**A less-folded elbow cannot reproduce the 14411 capture pose with this stock arm.** The exact alternative needs shoulder lift −2.130 rad against the installed −1.745 rad stop. The mismatch is present throughout the usable camera window. The whole hard-range screen also rules out the unlocked elbow within 4 mm of the blade center and 3° of the blade face at the miss. Giving it earlier preparation does not resolve that geometry. The measured timing of the ordinary branch is a better lead.

## Actual stock and a paid low donor

TT280’s public camera forecasts on ticks 70 and 72 projected positions only 6.03 mm apart at the later encounter. The tick-72 forecast was 2.47 mm from the evaluator’s native ball position, with 177 ms left. This was an offline clock comparison, not a deployed detector or a command based on the true future ball. TT280’s much later signed control reached less than 1 mm of actual lowering at that same time and did not touch the ball. [TT280 early optical and loaded replay clocks](../tt280_short_low/authority-clock.json) · [TT280 signed physical trials](../tt280_short_low/pulse-proof.json)

The motion below comes from TT280’s original native substep captures. Positive y points forward toward the net, and positive z is upward. Disk clearance is diagnostic geometry, not the referee outcome.

| Original stock offer | Actual outcome | Disk clearance proxy | Ball below blade at encounter | Blade forward in final 50 ms | Blade rise in final 50 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 14411 leg 0 | No touch | +7.21 mm | 87.55 mm | 35.36 mm | 35.55 mm |
| 9550 leg 2 | Paid low return | −6.83 mm | 63.02 mm | 30.90 mm | 8.38 mm |
| 2721 leg 0 | Paid control | −10.62 mm | 50.65 mm | 37.95 mm | 37.21 mm |

On 14411 the blade had already lowered 18.25 mm between tick 72 and the last-50-ms marker, then rose past its tick-72 height by 17.30 mm into the miss. Sampling the same path 25 ms earlier gives an 18.75 mm lower blade but costs 19.66 mm of forward travel. This describes the recorded path, not how a phase-delay intervention would respond. The paid low donor’s blade was 55.09 mm farther forward at contact and was itself folded and near its stops. This compares attained motion on different balls. It does not isolate causes, promise the same reply, or establish that rising is generally bad. The paid 2721 rose even more than the miss on a ball already closer to its center. [Original public and native capture tapes](../tt280_short_low/before-low.json.gz) · [All exact result rows and signed motions](summary.json)

## The angle limits leave no equivalent alternate

The inverse uses the compiled stock chain and nominal rigid grasp, with the gripper unchanged. Pan unrotates the pose. Because the three pitch axes are parallel, the transverse center and normal components reduce wrist roll to a two-by-two linear solve in cosine and sine. The unit-circle constraint makes a quartic in half-angle pan. Both physical face signs are considered. Closing the remaining planar links then gives the two possible elbow families, and each result is checked with compiled forward kinematics. This matches the task’s three blade-center coordinates and two normal coordinates without constraining rotation around the blade normal.

- All 300 independent in-range angle sets recovered the originating solution, with worst numerical round-trip error 3.6 × 10⁻¹⁰ rad. The miss’s exact inverse had eight geometric configurations across both face signs. Only the observed branch fits every stock stop. The near-side unlocked alternative misses the lift stop by 22.04°, and a long-roll alternative misses the elbow stop and needs at least 763 ms of nominal reference travel from tick 72.
- The stock pose remains unique at all 11 observed encoder ticks from 72 through 82 after clipping sampled soft-stop flex to the hard command range. Even at tick 72, the less-folded equivalent needs 16.69° of extra lift travel beyond its stop. Independently using the applied encounter reference as the exact target gives the same result.
- Paid donor 9550 and paid control 2721 likewise have only the familiar branch after clipping small measured overtravel at the soft stops. Literal encoder poses for these two are not exactly reproducible by hard-bounded references on the rigid-geometry model. Both nevertheless paid in the native physical plant.
- The 14411 tolerance audit covers **all 34,496 pan/roll intervals** within the installed hard limits. It expands each interval with conservative norm bounds on pose and projected phase uncertainty, including both face signs. Of 52 that survive the transverse pose screens, 26 project to a potentially matching elbow interval with elbow at least −1.10 rad. None also permits a legal shoulder lift, even before checking the wrist limit, collision clearance or loaded dynamics. The 177 ms reference-window screen also rejects a tolerant unlocked pose for the miss and both controls. The −1.10 rad family split matches TT191, whose unlocked tests used different blade poses and never established a general replacement. [Earlier stock-family study](../tt191_stock_branches/README.md)

A separate tolerant local search finds a same-branch 14411 candidate that gives 0.0418 rad of minimum lift/elbow room instead of 0.00035 rad, with at least 59 ms of reference change from tick 72. It moves the blade **up 3.10 mm and back 2.43 mm** and uses the full 3° face allowance. It was not issued. The instantaneous reference cone is deliberately not a proxy for driven authority. Its nominal fixed-normal downward cone was zero for the actual paid low donor at its contact-containing tick, and positive for the no-touch case. The comparison folds together neither inertia nor tracking and says nothing about contact quality.

**Next test** Use the public track to test an earlier change in the ordinary branch’s rise timing or encounter depth while protecting forward travel and face angle. Score the exact same incoming ball and matched paid routine controls with actual legal returns and clearance. No new action, reward, motor update, hardware change or opponent modification was made here. The exact conclusion is limited to these task poses and tolerance, not every low receive of the fixed arm.

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.experimental.tt283_stock_pose_authority
python -m pytest -q tests/test_tt283_stock_pose_authority.py
```
