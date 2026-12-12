# Can the learner prioritize movement errors that change the flight?

**Small nominal improvement, below the registered gate.** Weighting errors by the physical response yielded nine gains and four losses compared with ordinary regression. Both the net gain of five over ordinary and six over shuffled were below the required eight per 250. No live promotion.

| Late trajectory | Predicted legal | Mean clipped cost ↓ | Reference RMSE, rad |
|---|---:|---:|---:|
| Teacher | 247/250 | −3.12 | 0 |
| Ordinary | 224/250 | −1.57 | 0.0768 |
| Physical weights | 229/250 | −1.75 | 0.0771 |
| Shuffled weights | 223/250 | −1.49 | 0.0770 |

TT639 supplied the training grader. For each of 960 paid strokes from eight games, replay the teacher's movement from the public cue plus ten and try ±0.025 rad on each of five reference coordinates for the next ten controls. Record predicted ball departure speed vectors. Construct a matrix with one row per joint from the paired difference vectors divided by 0.70 m/s and limited to length three. Its row Gram matrix plus identity measures the cost of combinations of joint errors. If a pair fails to produce two exits, assign only a diagonal penalty for the missing response. The 10,560 trials including the reference trajectories cost 232 CPU seconds.

The direct readout fits one local affine model from the closest 80 recorded observations of ball, body, tracking error and joint motion. It minimizes squared reference error under those matrices, or identity for the ordinary fit, with slope regularization. It never calls the physics engine. The held calculation used the same late public packet, forecast ten references, then restored the teacher's original later target references for all variants. Fit quality was measured against four entire omitted games, one of which contributed 190/250 cases. Costs are clipped to [−5, 10]. The scores describe nominal continuations from teacher-prepared states only. They are not legal streaks or estimates of live play.

[Protocol](protocol.json) · [Training summary](model.json) · [Held results](summary.json) · [Experiment](../../scripts/experimental/tt640_sensitive_motion.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt640_sensitive_motion "$i" & done
wait
# On a clean rebuild create the training checkpoint with tt640_report fit.
for i in 0 1 2 3; do python -m scripts.experimental.tt640_report "$i" & done
wait
python -m scripts.experimental.tt640_report report
```
