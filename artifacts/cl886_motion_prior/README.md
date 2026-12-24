# CL886 · Table timing smoothed the arm. Joint coordination cost height.

[Protocol](PROTOCOL.md) · [Table statistics and pilot](../../scripts/continual/motion_prior.py) · [Direct readout](../../scripts/continual/motion_prior.cjs) · [Replay](../../scripts/continual/motion_prior_score.py) · [Results](results.json) · [Tests](../../tests/test_motion_prior.py)

**Keep the baseline.** Eight familiar two-second offers and four waits per role. The full movement prior improved two early pairs over freezing its body response, both in one room, but gave up seven near-target strikes compared with the original. Timing alone matched the baseline's early counts and active strikes, with lower jerk and fewer reversals but greater excursion after expiry. Inspect [CL887](../cl887_stop_forecast/README.md) before drawing conclusions about stops.

| Prior | Active second / pair / through fourth | Active / near 16 cm | Median run | Jerk / speed | Turns per moving s | Excursion ° |
|---|---|---|---:|---:|---:|---:|
| Plain | 7 / 5 / 3 | 19 / 8 | 2 | 706 | 17.14 | .121 |
| Full | 6 / 5 / 3 | 18 / 1 | 2 | 637 | 16.15 | .054 |
| Timing only | 7 / 5 / 3 | 19 / 8 | 2 | 592 | 13.24 | .162 |
| Permuted | 6 / 3 / 2 | 14 / 6 | 1 | 697 | 15.88 | .218 |
| Full with body fit frozen | 6 / 3 / 3 | 15 / 0 | 1 | 689 | 18.37 | .231 |

Each role missed 86915. No early or waiting play. All changed movement on seven activated drops relative to [CL869 plain](../cl869_rebound_power/README.md). Three baseline flights and two full flights were open at cutoff. Post-expiry motion is a median from four common 500 ms holds. The full arm had median active speed 13.73°/s vs 13.51 plain and 15.26 timing alone. Falling short of height can make motion look gentler.

## What came from table play

Use 4,187 paired 60 Hz increments from 25 points in 24 CL651 games. Pool lagged cross-products within points with a symmetric sign assumption and normalize by each joint's energy. Shoulder and elbow simultaneous correlation was .789 after shrinkage, shoulder and wrist −.553. Condition on the last applied change and the CL761 pitch and velocity requests. Only the next three pitch increments are read out. This extends [CL741](../cl741_action_memory/README.md)'s scalar correlation to a full matrix across joints and lags, with no special decay at the deadline. All other desk assistance and limits stay in place. The movement statistic stays fixed. Body adaptation uses the CL864 table-command practice prior and new encoders from preparation and play. It restarts per offer.

Check every new decision by separately conditioning on the previous command, then the requested outcomes. Reconstruct body weights from all prior delivered transitions. Check the same public history through the first differing action, optical timing, wrist packets, command and simulated contact replay. The historical metric's frozen label referred to a different initial filter. This study checks the frozen table fit explicitly. No closed-loop retention or physical deployment test.

With CL869 dependencies run `python -m scripts.continual.motion_prior` and `python -m scripts.continual.motion_prior_score`. Generation and scoring took 125.54 and 17.56 Python CPU seconds excluding child Node.
