# TT1880–82 · Can a joint movement rescue short returns?

A single adjustment averaged over 14 earlier teacher lessons earned **29/60 vs 26/60** on later archived shots. It saved five interior own-half losses and displaced two prior wins. An ordinary search over 36 movements tied it. The mechanism is plausible, with no advantage yet established over the cheaper search. These are isolated native continuations with recorded vision. Fresh closed-loop games remain necessary.

## From a desired ball departure to an arm motion

[TT1825](../tt1825_departure_limits/summary.json) suggested lowering the elevation of the ball's velocity change by 8° and increasing its magnitude by 1.5 m/s. We measured what the arm can achieve on [114 historical approaches](protocol.json) with projected height in [0.95, 1.12) m and time at most 17.5 controls. TT1451 lacked cuts at control six. Of the 114, 50 succeeded, 25 landed short on interior contact and 39 failed otherwise.

[TT1880](../../scripts/experimental/tt1880_joint_impulse.py) starts at control six. Each joint gets an early and terminal adjustment. Recompute the servo and encoder-dependent finish until stable. The physics probe saves incident velocity before the first contact step. All 110 touched originals reproduced departure, incident velocity and joint measurements within 5 × 10⁻¹¹. All 114 awards matched. The four batches used 279 CPU seconds.

Among 25 short returns, 20 signed single-axis changes covered 14, 16 coordinated changes covered 15 and the union covered 17 with hindsight. Only three had a measured interior option reaching both requested changes. A smaller change can still work.

[TT1881](../tt1881_inverse_impact/protocol.json) fits the local response of yaw, elevation, magnitude and two offsets to those movements for each shot. The teacher sees the outcome of attempted strokes on that very shot. It cannot select a deployed action.

| Teacher request | Awards of 25 | Paired usable contacts | Median elevation change | Median magnitude change |
|---|---:|---:|---:|---:|
| Elevation alone | 8 | 23 | −2.92° | +0.20 m/s |
| Magnitude alone | 11 | 24 | −1.17° | +0.44 m/s |
| Both | 16 | 23 | −3.67° | +0.52 m/s |
| Both × 1.65 | 11 | 23 | −3.11° | +0.51 m/s |
| Opposite | 0 | 24 | +2.47° | −0.80 m/s |
| Both without offset cost | 12 | 22 | −4.36° | +0.54 m/s |

The [joint solution](../tt1881_inverse_impact/summary.json) passed the planned test and recovered two shots missed by all 36 changes. It also shifted the contact by a median 16 mm in the measured tangent coordinates. Spin was unconstrained. These trials cannot attribute the gains solely to the requested quantities.

## Transfer to different launches

[TT1882](../tt1882_shared_impact/protocol.json) averaged all 14 earlier joint solutions, including failed lessons. The direct action uses the onset packet to decide eligibility, side and duration and adds fixed joint changes at control six. It uses no teacher observations at play time. The 60 later arrivals have different launch IDs. All panels had been studied previously.

| Later archived shots | Total | Prior wins retained | Short losses rescued | Other losses rescued |
|---|---:|---:|---:|---:|
| Prior | 26 | 26 | 0 | 0 |
| Mean lesson | 29 | 24 | 5 | 0 |
| Negative lesson | 26 | 21 | 1 | 4 |
| Best earlier award count, movement 27 | 29 | 24 | 4 | 1 |

Movement 27 earned 28/54 earlier vs 24 prior. Its later outcomes differed from the mean on six shots. The mean passed its [pilot criterion](../tt1882_shared_impact/summary.json). Its ten usable short-loss pairs gave median −1.49° and +0.19 m/s. [TT1920](../tt1920_short_warning/README.md) warned by control six on four eligible later arrivals including three short losses and no wins. The mean rescued two of those four. This subset is exploratory.

For verification run `.venv/bin/python -m pytest -q tests/test_tt1880_joint_impulse.py` with PYTHONPATH=.:src, EGL and one BLAS thread. For regeneration in a clean output tree, run each numbered module with `design` then `run 0`, adding slots 1 through 3 for TT1880 before starting TT1881. Preserve the earlier inputs and TT1920 receipt.
