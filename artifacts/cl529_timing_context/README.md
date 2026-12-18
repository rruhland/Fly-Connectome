# CL529 · Early movement reveals a change in response

[Plan](PROTOCOL.md) · [Test](../../scripts/continual/timing_context.py) · [Evidence](results.json)

Reuse the [CL528](../cl528_phase_memory/README.md) table filter and timing fit. Replay eight CL516 diagonal releases and eight CL521 center trajectories under updating, frozen, cold and assisted controllers. Sample only the early encoder with the actual sent setpoints. There is no rig label or special exploratory action. On tick 14, after the second movement, estimated delay was 0–.081 ticks for all eight ordinary runs and .225–.452 ticks for all eight combined changes. The split at .1875 classified every recording correctly then and at the end. Many first actions are shared. Treat this as transfer across recorded movements, with very few independent conditions.

| Error vs injected delay, ticks | Early read | Assign sample to wrong tick | Fixed zero | Fixed midpoint |
|---|---:|---:|---:|---:|
| Second move | .071 | .349 | .188 | .188 |
| End | .136 | .680 | .188 | .188 |

Classification survived even while the magnitude estimate became worse. Load, gain, optical and interaction changes accompany latency here. A coefficient may capture tracking error beyond the pure delay. [CL530](../cl530_learned_lead/README.md) tested its action consequence.

Run `python -m scripts.continual.timing_context`. Primary, .34 CPU seconds.
