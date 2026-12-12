# TT1458 · The frozen high block lost a legal return

**Keep the original stroke.** The TT1435 cue fired on five of eight new earned replies. The prior touched all five and returned one legally. The fixed block touched three, saved none and lost that one win. On launch 12319 it sent the ball up at 3.44 m/s and forward at 2.14 m/s. The ball bounced on the learner's half, 16 cm short of the net.

| Launch | Earned leg | Speed at line (m/s) | Height (m) | Cue tick | Prior | Frozen rule |
|---|---:|---:|---:|---:|---|---|
| 5979 | 2 | 4.40 | 1.13 | +6 | Fault on contact | Miss |
| 12319 | 3 | 4.29 | 1.13 | +7 | Legal | Fault on contact |
| 7709 | 2 | 3.94 | 1.15 | +7 | Fault on contact | Miss |
| 5717 | 3 | 3.87 | 1.15 | +7 | Fault on contact | Fault on contact |
| 7208 | 4 | 3.11 | 1.09 | — | Miss | Unchanged |
| 6381 | 2 | 3.86 | 1.15 | +7 | Fault on contact | Fault on contact |
| 8862 | 1 | 3.74 | 0.96 | — | Miss | Unchanged |
| 2871 | 1 | 3.39 | 1.15 | — | Legal | Unchanged |

Speed is longitudinal at y = −1.10 m. Total awards were 2/8 and 1/8, counting unchanged responses once per rule. The coverage requirement of four activations passed. The requirement of two net gains without losses failed. The cue caught four of six prior faults but neither missed contact. It can activate even when the arm is already in position to hit the ball.

## How practice changed

[TT1455](../../scripts/experimental/tt1455_high_partner.py) uses TT1225's physical far paddle search. It prefers a fast central rising trajectory with a timed reach certificate and keeps the ordinary fallback and clamp guard. Only the partner sees requests, ball state and candidate flights. The arm keeps the TT994 camera, body signals and public award history. The block uses TT1435's unchanged optical cue, pose and reference increments.

[TT1456](../tt1456_high_practice/) attempted eight complete paired TT957 games. The first prior game produced 12 earned replies at only 2.43–3.30 m/s. The second ended on the opening. No cue fired. The run stopped during the third start for time and supply, before the fixed run. Both completed games are retained. They are excluded from the eight paired trials.

[TT1457](../tt1457_high_supply/checked.json) instead selected the steepest prior legal learner departure above 3.8 m/s vertically with an earned response per TT1286 slot, excluding both original TT1435 launches. Eight assignments qualified. This historical selection gave the partner opportunities to hit down from higher positions. It changes the distribution of practice.

Reproduce the original point from launch with live vision and the player's historical memory. Check every action through that departure. Change only the requested far response on the selected leg. Require an actual pre-contact commitment and a different incoming bounce from the archive. At the first public activation save the native state, finish the original stroke, reissue its commands and branch with the fixed block. Check the entire original event stream on reissue and the common incoming arrival on both branches. No alternate action is evaluated by the player. Stop at award or point end. This measures isolated responses on inspected assignments. No continued play or fresh generalization is established.

[Audit code](../../scripts/experimental/tt1458_high_audit.py) · [Summary and source hashes](summary.json) · [Tests](../../tests/test_tt1458_high_audit.py)

Run from the repository root with the two retained TT1456 receipts.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1457_high_supply
.venv/bin/python -m scripts.experimental.tt1458_high_audit
.venv/bin/python -m pytest -q tests/test_tt1458_high_audit.py
```
