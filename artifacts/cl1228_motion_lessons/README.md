# CL1228 · Learning individual movements from simulated bounce practice

[Protocol](PROTOCOL.md) · [Selection](../../scripts/continual/motion_lessons.py) · [Training intervention](../../scripts/continual/motion_lessons.cjs) · [Extraction and replay](../../scripts/continual/motion_lessons_score.py) · [Examples](examples.json) · [Results](results.json)

**Training only.** [CL1224](../cl1224_paired_reach/README.md) identified possible second and third hits on the same start using future outcomes. Generate new camera and motor histories in those training rooms, one at each response, while allowing lateral control and roll to operate. Choose the best success class on each training start, prefer smoother motion, then break ties by summed squared ranks across training starts. The intervention applies to three pitch joints for at most 30 authorized exchanges beginning at the first readout. Replay checked the clipped and quantized movement and reconstructed each complete history. This uses hindsight on purpose. Only the [separate player test](../cl1229_movement_field/README.md) measures behavior without that assistance.

| Training rebound | Drops | Powered second | Through third | Through fourth |
|---|---:|---:|---:|---:|
| .66 | 32 | 27 | 15 | 0 |
| .76 | 32 | 27 | 24 | 8 |

Distill 1,116 sorted examples of a public input, three issued changes in encoder counts and an outcome weight. Inputs are forecast contact number, remaining time, mean command offset, tracking error, previous change, incoming speed and optical rebound estimate. Use the current ratio when present, otherwise the previous confirmed observation from this installation or the population estimate. Consecutive second and third hits receive weight 1. Examples approaching the second hit on a second-only success receive .2. Other examples receive .025. No seed, true rebound, contact label, sequence index or future joint movement enters the test input. Outcome weights are used for fitting only.

Run `python -m scripts.continual.native_batch motion_lessons 0 1 2 3` then `python -m scripts.continual.motion_lessons_score`. Python CPU 367.53 s generation and 99.29 s verification, excluding Node.
