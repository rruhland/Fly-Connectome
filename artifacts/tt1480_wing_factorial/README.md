# Forward speed and pitch in fast-wing practice

Lower pitch increased median forward ball exit speed by 0.41 m/s and earned two net returns across the 31 archived approaches. The speed request achieved only 0.035 m/s more forward paddle speed at touch versus the requested 0.45 m/s. The experiment therefore tested a small speed increase. None of the alternatives recovered the nine TT1470 faults that had resisted both late practice banks.

| Paired approach group | Prior | More speed | Lower pitch | Both |
|---|---:|---:|---:|---:|
| All 31 | 11 | 10 | 13 | 10 |
| Left 18 | 6 | 6 | 7 | 6 |
| Right 13 | 5 | 4 | 6 | 4 |
| Prior losses recovered | | 1 | 5 | 3 |
| Prior wins lost | | 2 | 3 | 4 |

| Intervention contrast | Paired touches | Median pitch change at touch, ° | Median paddle forward speed change at touch, m/s | Median ball forward exit speed change, m/s | Median center displacement at common tick, mm |
|---|---:|---:|---:|---:|---:|
| More speed vs prior | 27 | +0.46 | +0.035 | +0.065 | 5.4 |
| Both vs lower pitch | 27 | −0.10 | +0.024 | +0.019 | 6.0 |
| Lower pitch vs prior | 28 | −2.42 | +0.004 | +0.410 | 6.5 |
| Both vs more speed | 27 | −3.43 | −0.002 | +0.524 | 9.7 |

The speed-only request achieved a +0.058 m/s median increase at the common tick. At touch it added +0.047 m/s along the face normal. Four paired touches achieved at least +0.20 m/s forward paddle speed. Lower pitch increased forward ball speed under both speed conditions with negligible median change in forward paddle speed. The paired contrasts still moved the center, especially on some right-wing shots. The intended speed change remains an open physical test.

Reissue all 31 TT1430 fast wings from their onset cuts. For each shot compare the original tape against a +0.45 m/s court-forward paddle-speed request, a −6° face-pitch request, and both requests together. Keep the original commands from the common measurement tick onward. The teacher places that tick one control before the last full precontact tick on the prior stroke, or before the closest approach on a prior miss. [TT1430](../tt1430_mixed_cuts/README.md) · [TT1470](../tt1470_wing_contact/README.md) · [TT1471](../tt1471_new_recoveries/README.md)

Test positive and negative command changes in three time blocks starting at onset. Use their native body response to fit bounded rate changes for the two factors, with penalties for changes to paddle center, yaw and lateral and vertical velocity. Repeat the local fit once. The inverse uses the common-tick body state. All scored touches occurred at least 0.75 controls after that tick. The referee provides the cuts, clock and practice measurements. All 31 prior awards, contact flags and exit velocities matched the cut archive. This teacher experiment took 52.6 process CPU seconds with slot 1 on historical stimuli.

Reproduce from the repository root with the existing pinned protocol.

```sh
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONPATH=.:src
.venv/bin/python -m scripts.experimental.tt1480_wing_factorial run 1
.venv/bin/python -m pytest -q tests/test_tt1480_wing_factorial.py
```

[Protocol](protocol.json) · [Receipts](summary.json) · [Runner](../../scripts/experimental/tt1480_wing_factorial.py) · [Tests](../../tests/test_tt1480_wing_factorial.py)
