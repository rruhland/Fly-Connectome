# CL1150 · A first-drop benefit on two previously misaligned views

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/blade_start.py) · [Replay](../../scripts/continual/blade_start_score.py) · [Results](results.json)

Four stationary simulated light-wall installations from [CL1142](../cl1142_clear_desk/README.md). This development panel motivated the [instant blade observer](../cl1147_blade_roll/README.md). Keep automatic setup and joint learning. Compare to raw input and [CL1145](../cl1145_learn_vertical/README.md) learning from previous visible falls.

| Observer | First starts / 4 | First active seconds / 4 | Starts / 32 | Active seconds | Pairs | All active |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 1 | 1 | 23 | 21 | 6 | 31 |
| Prior falls | 1 | 1 | 28 | 26 | 8 | 38 |
| Current blade | 3 | 2 | 30 | 26 | 7 | 38 |

The two [views flagged for poor alignment](../cl1151_level_view/README.md) both acquired starts. Only 114219 yielded an active strike. On 114228 the ball left after the initial passive contact. The remaining denied first drop, 114210, already had a clear held view. The earlier start benefit did not translate into more total hits than learning from falls. The blade observer lost active second 114204 relative to both controls and pair 114235 vs prior falls. Preparation flags six vs seven with prior falls, including new flags on 114202 and 114207. Rapid turns 2.87 vs 2.94/s and jerk per speed 737 vs 721. All medians one, best five, one open trace each and no activation on four held trials each. [Substitution errors](../cl1149_roll_challenge/README.md) still preclude physical use.

Run `python -m scripts.continual.native_batch blade_start 0 1 2 3` then `python -m scripts.continual.blade_start_score`. Generation 180.99 and replay 49.32 Python CPU seconds.
