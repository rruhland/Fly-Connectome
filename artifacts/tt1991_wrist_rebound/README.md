# TT1990–92 · Estimate paddle rebound at the table with a wrist camera

The wrist estimated an effective rebound of **0.929** from nine of ten gentle table strikes. Substituting this estimate for TT1970's assumed 0.8 sustained all three matched drops to 4.5 seconds. First rises were closer to the 120 mm target overall, while rises two through ten were less accurate. [Table estimates](summary.json) · [Drop results](../tt1992_rebound_transfer/summary.json)

## Acquisition and fit

TT1990 replayed the ten published TT1710 feed conditions but generated its own motor commands. The near arm started at the same rolled neutral pose. It used the wrist's 60 Hz RGB silhouette of the known 40 mm ball to time the return to level and reopening after the strike. The routine used TT1960's wrist orientation fit and the surveyed table-frame encoder chain. It read no fixed camera stream or archived two-camera motion record. All ten trials had an incoming legal table bounce, a clean paddle contact and a separation. Independent native reissue verified the event and encoder histories and checked the assembly at every solver interval. [TT1710 conditions](../tt1710_departure_view/README.md) · [TT1990 packets](../tt1990_wrist_feed/manifest.json) · [Acquisition runner](../../scripts/experimental/tt1990_wrist_feed.py)

TT1991 selected observed rising and departing segments from the wrist history. It fit the sphere's pixel center and area over each flight using the observed camera poses, known gravity and approximate drag. The common-contact variant constrained the two arcs to meet at the surveyed face depth. It used the height of the earlier table reversal as a weak anchor and approximated paddle contact as instantaneous. The physical ratio compares the two fitted speeds at transition. The effective ratio uses mean outgoing speed over the visible departure divided by the fitted approach speed, analogous to the TT1711 displacement estimate. The shared fit's visible departure horizons were 0.215–0.493 s. [Estimator](../../scripts/experimental/tt1991_wrist_rebound.py) · [Recorded fits before referee grading](ungraded.json)

| Fit | Accepted / 10 | Median speed ratio | Median absolute speed-ratio error | Median absolute contact-time error | Median effective ratio |
|---|---:|---:|---:|---:|---:|
| Per-frame diameter, separate arcs | 0 | — | — | — | — |
| Image projection, separate arcs | 9 | 0.976 | 0.068 | 0.69 controls | 0.978 |
| Image projection, common contact plane | 9 | 0.962 | 0.059 | 0.29 controls | **0.929** |
| Simulation referee | 10 | 0.891 | — | — | — |

The native referee ratio uses the absolute longitudinal speeds at touchdown and separation. Faster feeds had the weakest incoming fit. Across the three accepted feeds in the two fastest speed groups, only four to six inbound frames remained and the median absolute approach-speed error was 0.328 m/s, vs 0.062 m/s over all nine accepted feeds. Their common-contact speed ratios exceeded 1.1. The fourth fast feed supplied too few usable incoming observations. The occlusion near the paddle forces the fit to extrapolate, and a partly visible contour gives unreliable range. The referee measures native contact durations separately. The camera fit has no event access. The TT1711 paired-camera study found 0.901 split and 0.822 effective from its different acquisition and observation windows. [Per-feed residuals and referee comparison](summary.json) · [TT1711](../tt1711_separate_flights/README.md)

The segmentation was developed on these ten feeds after inspecting wrist visibility and replay timing. Odd and even lateral offsets gave effective medians of 0.940 and 0.929. Both offsets contributed to the deployed fit. Those paired offsets give a consistency check within this setup. No fresh table calibration feed or physical hardware was used.

## Transfer to the TT1970 player

The matched comparison changed only the frozen rebound prior. It reused the original release and physics of J, K and L, the TT1960 camera fit, TT1970 surveyed paddle geometry and encoder-derived motor delay, and the original within-bout TT1840 tilt correction. The inherited motor response uses encoder traces from earlier games with other cameras. Each new player started with zero bounce trials. The independent table coefficient was passed in without rounding or fitting to any drop. [TT1970](../tt1970_wrist_chain/README.md) · [TT1992 runner](../../scripts/experimental/tt1992_rebound_transfer.py)

| Profile | Wrist estimate flights | Assumed 0.8 flights | Wrist first rise | Assumed 0.8 first rise |
|---|---:|---:|---:|---:|
| J | 15 capped | 13 capped | 136.00 mm | 169.27 mm |
| K | 14 capped | 14 capped | 99.26 mm | 130.11 mm |
| L | 13 capped | 13 capped | 116.63 mm | 165.68 mm |

Mean absolute first-rise error was 13.37 mm with the wrist estimate and 35.02 mm with 0.8. For flights 2–10 the errors were 24.63 mm and 12.06 mm, respectively, with 0.8 closer in each profile. Capped counts can differ because of cadence. The pilot shows that a wrist-derived coefficient can stand in for the assumed value for survival across these three releases. It gives mixed precision and leaves the bias of the wrist-only table estimate visible. Native replay verified all 42 new consecutive awards and minimum blade-to-gripper clearance of 2.52 mm. [Trial tapes and checks](../tt1992_rebound_transfer/summary.json)

## Reproduce

Run from the repository root on CPU 3 with EGL and one BLAS thread. The tests reconstruct 558 acquisition commands, the rebound estimate and 810 public drop commands from the retained packets.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1990_wrist_feed
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1991_wrist_rebound
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1992_rebound_transfer
taskset -c 3 .venv/bin/python -m pytest -q tests/test_tt1990_wrist_rebound.py
```
