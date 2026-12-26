# CL1234 · When is there time to lift again?

[Protocol](PROTOCOL.md) · [Evaluator](../../scripts/continual/fourth_margin.py) · [Results](results.json) · [Tests](../../tests/test_cue_play.py)

**The early forecast leaves a useful opportunity on the stronger rebound. Waiting for confirmation closes most of it.** The weaker response needs a different preceding movement. The calculation holds contact times, incoming velocities and normals fixed. These are hindsight diagnostics on simulated histories and cannot establish a real arm's physical limit.

From 32 [CL1232 fresh](../cl1232_response_blend/README.md) drops, 14 powered the second and third hits. Thirteen touched the fourth and none powered it. At the first provisional and first confirmed fourth request, replay the joint response known at that instant. Use [CL1087](../cl1087_first_write_frontier/README.md) to bound possible speed across four blade filters at the actual contact time. Require at most eight counts per step and at most eight counts of step change for smooth motion. The steering constraint asks to keep pitch within one degree of the public target. Numbers are counts and medians over available cases. Positive timing error means a late forecast.

| Response and evidence | Cases | Lead, ms | Timing error, ms | Smooth feasible | Also steering | Smooth with first issued change fixed |
|---|---:|---:|---:|---:|---:|---:|
| .66 provisional | 4 | 158 | +26 | 0 | 0 | 0 |
| .66 confirmed | 2 | 34 | +7 | 0 | 0 | 0 |
| .76 provisional | 9 | 230 | +25 | 7 | 4 | 4 |
| .76 confirmed | 9 | 97 | −13 | 2 | 2 | 2 |

On the .66 cases the required median was 237 mm/s and the actual median was −102. Even removing the smoothness and steering constraints left zero feasible cases. On .76, 50 mm/s was needed and the median was −2. With the initial forecast's response model and the recorded commands, the median predicted speed at the requested arrival was 104 mm/s vs 21 at the actual arrival. Median absolute error at the actual time was 42 mm/s. Timing and the model of how a movement affects the paddle both matter. See [CL1235](../cl1235_cue_lessons/README.md) for an attempt to learn the timing difference.

Run `python -m scripts.continual.fourth_margin`. Python CPU 1.81 s.
