# CL237 · A forward strike left the hardest low inputs untouched

[Protocol](PROTOCOL.md) · [Teacher](../../scripts/continual/intercept_depth.py) · [Scoring](../../scripts/continual/intercept_depth_score.py) · [Results](results.json) · [Tests](../../tests/test_intercept_depth.py)

An independent review found 14 [CL227](../cl227_successors/README.md) inputs on 13 launches forecast below 1 m and descending at y = −1.53. Among the 248 demonstration strokes none had struck at y ≥ −1.50 below 1.10 m. All 56 retrieved paths on these inputs came from strikes behind −1.53. Nine inputs had no legal option. This includes seven of all 14 uncovered later balls.

Use the public CL225 trajectory forecast, sample 64 depths between −1.50 and −1.43 and compare to 64 across the four retrieved depths' range. The teacher uses the fitted kinematics, CL220 lower joint samples, analytical wrist roll, travel estimate and lateral and depth projection in each band. Keep the best eligible static-clearance solution per depth quartile. Approach a preparatory reference and drive through the chosen pose with bounded commands. Include every empty slot as a failure. All existing proposals reproduced.

| Stage | Forward | Demonstration depths |
|---|---:|---:|
| Inputs with usable projected ball position | 14 | 13 |
| Inputs with a sampled face solution | 5 | 8 |
| Inputs with a reachable candidate by the speed screen | 5 | 8 |
| Inputs with a projected drive | 5 | 7 |
| Native attempts / slots | 15 / 56 | 25 / 56 |
| Attempts making contact | 12 | 25 |
| Inputs with contact | 4 | 7 |
| Inputs with a legal return | 0 | 4 |
| Inputs with a stable return | 0 | 3 |

The original four paths covered eight inputs for contact, five for a legal return and three at nominal and both ±1 mm. The demonstration-depth teacher gained one nominal input (37) and lost two (1 and 60). It stabilized 35 but lost stable coverage of 60. Neither teacher produced a stable response on any of the nine previously uncovered inputs.

**Stop this forward teacher.** Only three of twelve measured contacts actually fell in the intended forward band. Median contact y was −1.548 m forward, −1.620 for the depth control and −1.622 originally. The forward contacts were all on 33, 35, 49 and 60, each already covered. The forward teacher found a pose on just one previously uncovered input, 30, where none of three trials touched. Static poses and projected velocities do not ensure the arm will arrive. This test cannot exclude other configurations. Keep all assigned shots.

Run python -m scripts.continual.intercept_depth for missing shards then python -m scripts.continual.intercept_depth_score in the CL161 environment. 138 native branches and 74.46 worker CPU seconds, much of it in geometric screening.
