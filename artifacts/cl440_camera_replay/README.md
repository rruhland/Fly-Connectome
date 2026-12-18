# CL440 · Offline rehearsal for the two cameras

[Protocol](PROTOCOL.md) · [Frame writer](../../scripts/continual/camera_fixture.py) · [Replay](../../scripts/continual/camera_replay.py) · [Check](../../scripts/continual/camera_replay_score.py) · [Results](results.json) · [Faster replay and queue guard](../cl441_fast_rgb/README.md)

Regenerated the two CL434 online trajectories. Both full video hashes, view choices and physics tapes matched. Both streams contained 90 pairs. The first used stereo for 85, outside alone for five. The second used stereo for 76, outside alone for 14. Recovered all 89 and 88 delivered public position and velocity packets within 1e−10 absolute tolerance. The first pair lacks a velocity and the last changed pair would arrive after the horizon. Bitwise floating-point equality was too strict after camera serialization, with an initial difference of 5.2e−17.

On decoded RGB pairs, original detection and projection took 29.93 and 29.25 ms median, 47.10 and 52.00 ms p99. 28 and 19 pairs exceeded 33.33 ms. Timings exclude image capture, file I/O, registration, startup, control and motor communication. Use the paired test in CL441 to estimate the speedup. Simulation timing and ideal registration are assumptions.

With CL432 settings and the original local calibration, run `python -m scripts.continual.camera_fixture 0 /tmp/drop0` and repeat with 1 and /tmp/drop1. Then `python -m scripts.continual.camera_replay_score /tmp/drop0 /tmp/drop1`. The frame folders contain lens information and remain private. Primary, 9.51 CPU seconds for scoring including imports. Fixture creation separate.
