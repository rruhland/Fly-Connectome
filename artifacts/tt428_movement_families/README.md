# TT428 — Keep one learned movement family for each inbound ball

**One learned family rescued an exact mixed opening, but the strategy did not improve typical rally length.** On 16 fresh mixed starts the mixture returned 6 of 21 actual far deliveries, versus 5 of 19 for the data-matched single head. Both had median zero. On 16 further stock wider starts both paid 17 of 33, but the mixture's median fell from one to 0.5. Use the single-head reference. [All 64 teacher-free points and exact arrivals](results.json)

| Independent 16-start panel | Mixed single | Mixed mixture | Wider single | Wider mixture |
|---|---:|---:|---:|---:|
| Own legal / actual far deliveries | 5/19 | 6/21 | 17/33 | 17/33 |
| Actual paid openings / delivered | 4/15 | 5/15 | 9/16 | 8/16 |
| Powered answers to legal own strokes | 4 | 6 | 17 | 17 |
| Median own returns | 0 | 0 | 1 | .5 |
| None / at least five / at least ten | 12 / 0 / 0 | 11 / 0 / 0 | 7 / 0 / 0 | 8 / 1 / 0 |
| Longest point in own returns | 2 | 2 | 4 | 5 |
| Near terminal touch fault / untouched | 7 / 7 | 8 / 7 | 13 / 3 | 15 / 1 |
| Eligible far failure / no legal opening feed | 1 / 1 | 0 / 1 | 0 / 0 | 0 / 0 |

Mixed points had one longer, one shorter and fourteen ties. Wider had three longer, four shorter and nine ties. All 15 mixed and all 16 wider physical openings were exactly matched. The extra wider five-round point happened after a shared paid opening and different subsequent play. The wider mixture lost the exact 14376 opening and saved none. In mixed, 15432 kept its exact legal opening and acquired a powered answer. No later paired incoming flight stayed identical after the earlier near strokes changed.

On mixed release **8696**, the two policies had the same public inputs through the first changed command at tick 70. Both made physical contact within a millimeter of the same point. The learned family increased actual forward/upward ball speed from 2.38/3.25 to 2.62/3.39 m/s. The new opening legally paid and drew a powered answer. The full point grew from zero to two legal returns, not two separately rescued identical balls. [Mixed single](mixed-single.json.gz) · [Mixed mixture](mixed-mixture.json.gz)

This was not an inactive gate. Every family acted, with 10/8/3 latches in mixed and 15/12/6 in wider. In the common recorded portion of each pair, 736 mixed and 1,299 wider actually issued commands differed by more than .025 normalized units. Median per-point p95 command CPU after camera was 1.10 → 1.09 ms in mixed and .96 → .90 ms in wider. The direct action clock and native opponent law did not change. [Wider single](wider-single.json.gz) · [Wider mixture](wider-mixture.json.gz)

## Why group by reception?

A direct controller can average multiple plausible teacher responses into a bad stroke. TT410 grouped whole demonstrated movements by an offline trajectory signature, but compared its changed field to an older different pupil. TT428 instead holds data, causal recurrent features, baseline joints, signed action scaling, timing and recovery constant. Only the single-versus-family readout changes. [Prior whole-joint mode study](../tt410_early_whole_motion/README.md) · [Frozen assignments and controls](protocol.json)

The two fits see exactly the same inputs and issued targets from 144 complete prior practice points, including the narrower recurrent courses and 40 mixed points with physically enacted teaching. A genuine legal return and powered answer qualify a reception. There are 439 such eligible reception groups with two stable early inward observations and 12,565 action labels. Every label is an actual issued signed correction relative to the same TT399 body reference. The fit does not receive a prescribed target, stroke identity, or native state at deployment. The awards and actual contact clocks are offline delimiters only. [Acquisition and family fit](fit.json)

The treatment assigns one latent family to the whole earned receive when fitting three regularized joint readouts. An EM round updates a family's direct feedback coefficients and estimates how well that family accounts for the issued commands throughout each received ball. Its early mode prior also uses the camera, encoder, issued reference and recurrent sensory history available at the live cue. As soon as two observations agree that a ball is coming in, the policy takes the most probable learned family and latches it until visible departure. Every ensuing joint delta is freshly computed from current inputs. There is no motion queue, trajectory playback, near-side planning, goal search or backpropagation. Before the cue the treatment and the control use the same single-head feedback. [Frozen weights](families.npz)

On 70 receptions from 21 fully excluded training releases, the hindsight-best family reduced median signed action RMSE from .404 to .370. But a causal early gate chose that same family only 26 of 70 times, and its error was .406. This suggests the fits separate some actual movements, but not that the early observations reliably identify which movement to use. The result is diagnostic and did not change the plan to play every assigned held point.
