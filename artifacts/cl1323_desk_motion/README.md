# CL1323 · Compare the whole opening

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/desk_motion.py) · [Results](results.json)

**Four of eight recorded openings found visual matches. Zero also matched encoder travel within 5 mm at 200 ms.** Compare the eight public [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) Reactive 8 activations with 32 [CL1321](../cl1321_landing_bias/README.md) development releases using CL1296. Match within 32 ms between the first two observed lows and one held ball radius in rise and sideways change, including when requiring adjacent observations. Thirty simulations provided both lows.

| Median | Desk 65 | Simulation |
|---|---:|---:|
| Visible interval, ms | 224 | 264 |
| Apparent rise, radii | 2.19 | 3.38 |
| Sideways shift, radii | +2.41 | +1.48 |
| Largest opening increment, counts | 13 | 7 |
| Requested height change at 100 / 200 ms, mm | +26 / +28 | −17 / +10 |
| Measured height change at 100 / 200 ms, mm | +6 / +22 | −5 / −12 |

Use the local vertical tangent of the three pitch axes and linearly interpolate by read time. Ignore flex, exact geometry and other joints. The older real controller requested an immediate lift. The simulated player prepared for the following contact by dipping. This changes the apparent flight even on identical hardware. See [matched commands](../cl1324_lift_window/README.md).

The accelerated simulator reproduced all 390 contacts across the original branches and two altered commands per start. Maximum numerical discrepancy 1.47e−13. Capture uses the elbow response and relabels the nearest player only for the fork interface. The branch builder ignores the separate score records passed with those trajectories.

Run `python -m scripts.continual.desk_motion` with the public Git object available. Capture and audit 34.95 CPU s excluding parent subprocesses.
