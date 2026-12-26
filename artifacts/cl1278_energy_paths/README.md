# CL1278 · An opening that moves downward can still support a fourth contact

[Protocol](PROTOCOL.md) · [Search](../../scripts/continual/energy_paths.py) · [Tests](../../tests/test_fast_impact.py) · [Results](results.json)

**Retaining the first strike reached 12 powered triples in 16 weak-ball development drops.** Removing that constraint reached 11. The recorded online player had none. This is a hindsight search result. The best movements are too sensitive to physics to reuse as actions.

| 16 starts, through contact 2 / 3 / 4 | As evaluated .675 | Original joint response | Same commands .57 | Same commands .775 |
|---|---|---|---|---|
| CL1272 issued | 13 / 11 / 0 | 13 / 10 / 0 | 4 / 0 / 0 | 11 / 10 / 0 |
| Optimize from activation | 14 / 13 / 11 | 13 / 3 / 1 | 4 / 0 / 0 | 8 / 3 / 0 |
| Preserve through first strike | 14 / 13 / 12 | 12 / 8 / 1 | 3 / 0 / 0 | 9 / 5 / 0 |

The paddle was moving downward at 30 of the 31 active CL1272 first contacts across both ball levels. On the 11 earlier successful weak-ball pairs the median third-contact speed went from 137 to 100 mm/s with the opening locked. Median third-contact height fell from 16 to 2 mm in world coordinates. The mean pitch reference at this point stayed closer to the starting position, leaving more upward travel. All 11 reached a fourth hit with median speed 271 mm/s and only 46 mm rise, barely above the 45 mm threshold. No fifth qualified. The optimized motion changed several axes at once. These comparisons cannot isolate the effect of any single movement.

Start from recorded increments. Mutate time spans with correlated changes and retain up to 16 distinct high-scoring candidates across 24 batches of 192. Project the five references to reachable positions given the fixed stop, bound each increment and its change to eight counts, retain both 34-count position limits. Keep the earlier measurements and command history. Score length first with additional terms for the next impact, centered hits, rise and command smoothness. Count no credit for the initial strike. All feedback after the fork comes from evaluating the entire future. The alternative joint and ball responses hold initial states and commands fixed. There are no new camera decisions or checks on changed expiry times.

Run `python -m scripts.continual.energy_paths`. Worker CPU 27.43 s. [CL1279](../cl1279_tolerant_motion/README.md) tests robustness and independent replays.
