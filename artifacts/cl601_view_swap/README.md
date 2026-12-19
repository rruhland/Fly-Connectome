# CL601 · Do one-flight failures follow the cameras?

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/view_swap.py) · [Verifier](../../scripts/continual/view_swap_score.py) · [Evidence](results.json) · [Tests](../../tests/test_drift_echo.py)

Reused the CL599 updating inverse without changes. Changed the registered external and gripper optics together, including the RGB mount survey. Same starting joints, ball, racket, case seed and physics per pair. The second camera combination produced a single flight in every case, regardless of which physical setup it observed.

| Release group | First camera pair | Second camera pair |
|---|---|---|
| Block 0 originally first | 14, 16 | 1, 1 |
| Block 0 originally second | 15, 16 | 1, 1 |
| Block 1 originally first | 12, 14 | 1, 1 |
| Block 1 originally second | 14, 14 | 1, 1 |

All 16 first proposals were issued at tick 10, 44–58 ms before impact. Every changed camera setup altered that initial action. The first pair supplied one external-only estimate followed by three triangulated estimates through that action. On the second pair **all four estimates used external apparent size alone**. At that write the first pair gave y velocities between −.023 and +.026 m/s and the second gave +.161 to +1.060 m/s. Initial y velocities were −.025 or +.022 m/s. The learner was never told those initial velocities. This velocity comparison was prompted by the outcome and is exploratory.

The camera combination caused the large change under these conditions. The crossover cannot distinguish a wrist visibility problem from failures of ray matching, distorted apparent ball size, or the survey itself. Counted flights are capped at six seconds. No real camera pairing has been validated. The next comparison should recover useful early movement on a degraded view without giving up the paired estimates or using a known release state. Check the [earlier monocular failure](../cl493_deadline_view/README.md).

Use CL524 settings and run `python -m scripts.continual.native_batch view_swap 0 1 2 3`, then `python -m scripts.continual.view_swap_score`. Primary implemented and verified this study. Reported CPU seconds were 262.51.
