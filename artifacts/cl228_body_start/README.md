# CL228 · Restoring the practiced arm state did little for later balls

[Plan](PROTOCOL.md) · [Intervention](../../scripts/continual/body_start.py) · [Scoring](../../scripts/continual/body_start_score.py) · [Results](results.json)

Use the 34 later earned balls of [CL227](../cl227_successors/README.md). Recover the arm and paddle at the public decision cue on earlier successful demonstrations. Advance the practice command prefixes from native cuts at 480 Hz, checking their 103 joint states and references against the original readings. Keep the new ball, opponent, forecast, chosen paths, offsets, clocks and rules. For diagnosis alone substitute the arm joints, paddle, velocities, references and warm starts. Rebuild the bounded command increments from the substituted reference. No new external collision was detected at substitution. Every unchanged outcome and approach reproduced. The start states were individually achieved in practice. The new combinations need not be reachable within the actual preceding recovery.

| Body state | First proposal A / B | Any legal A / B | Any stable A / B |
|---|---:|---:|---:|
| Actual | 11 / 4 | 13 / 7 | 11 / 7 |
| Source of each proposed stroke | 11 / 5 | 15 / 8 | 11 / 6 |
| Other launch on same side near source flight time | 10 / 6 | 13 / 8 | 11 / 6 |
| Common medoid of the practice states | 8 / 3 | 13 / 5 | 9 / 4 |
| Any body state and path in hindsight | — | 15 / 9 | 11 / 7 |

The panels have 23 and 11 arrivals. Each state offers four paths, with stable wins required to hold at ±1 mm. The first proposal from its own starting state rescued three and displaced two. The unrelated state tied that total. The best possible combination restored only four of 14 uncovered inputs and zero new stable inputs. **Stop targeted recovery for these paths.** This experiment does not rule out a different preparation strategy coupled to new strokes. The next diagnostic changes the previous legal return to test whether the resulting physical reply can be handled.

1,502 native branches and 81.92 worker CPU seconds. Run `python -m scripts.continual.body_start` for missing shards in the CL161 environment and `python -m scripts.continual.body_start_score` for verification.
