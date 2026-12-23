# CL706 · The body response was recognizable before the next strike

[Registered plan](PROTOCOL.md) · [Memory and study](../../scripts/continual/timing_recall.cjs) · [All 32 offers per method](results.json)

**Repeat the archive comparison.** On returning to body A, after six measured intervals, the earliest response model ranked first on 8/8 histories. Its share ranged from 35% to 95% across four candidates including current learning. On the 16 repeated visits the archive reached four active hits on 10 vs 8 with fresh learning and 7 with pooled memory. Against fresh learning it gained three and displaced one. Removing its strongest history left one extra win. The advantage over a uniform mix was just one. This is a small developmental result.

## Four consecutive drops per history

Each cell through Return A is the number of four-hit openings on eight offers. Hits must be consecutive from the first, with upward speed above 10 mm/s and rise of at least 45 mm. Repeats combine the last two columns of the schedule.

| Method | New A | New B | Repeat B | Return A | Repeats /16 | All pairs /32 | All four /32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh lag learning | 3 | 4 | 5 | 3 | 8 | 25 | 15 |
| Pooled history | 3 | 2 | 3 | 4 | 7 | 20 | 12 |
| Prediction-weighted memory | 3 | 3 | 6 | 4 | 10 | 25 | 16 |
| Equal weights | 3 | 3 | 6 | 3 | 9 | 25 | 15 |
| Exchanged stored axes | 3 | 2 | 5 | 3 | 8 | 25 | 13 |
| Fixed lead | 3 | 3 | 5 | 3 | 8 | 25 | 14 |
| Hold inactive references | 0 | 0 | 3 | 2 | 5 | 20 | 5 |

There is a switching cost. On first B the archive lost one pair and one four-hit opening in aggregate vs fresh learning. Across all 32, its four-hit count improved by only one. Pooling reduced average early prediction error most among the intact histories (0.074° vs archive 0.081° and fresh 0.099°), but achieved fewer pairs and triples. The controllers generate different trajectories. Prediction scores alone cannot select the best policy.

**Recovery replicated.** With fresh timing, proportional relaxation on idle joint requests gained 11 four-hit openings and displaced one vs holding those targets. Both families improved. After leaving the face, 29/31 ended near rest vs 0/31 for the hold. **The extra benefit of learning time within a single drop over a fixed lead did not repeat at the specified margin.** Pairs tied at 25. Four-hit count was 15 vs 14. Keep that fixed control.

## Memory boundary

For each new offer the physical state, optical history, active command queue and joint inverse start fresh from the same CL694 snapshot. The only continuing information is a JSON round trip of each joint's regression statistics for observed shortfall after actual writes. Each prior response model and the current learner predict the next shortfall. Score before updating on new measurements. Cumulative squared prediction error determines the exponential weights for the per-joint delay readout. The current local fit is updated on every complete exchange and archived at the end. No body, seed, phase or reward enters the stored representation.

The ensemble uses a common 0.25° error scale and treats the current fit as another candidate. This uses the predict, score and reweight concept of [River's EWA regressor](https://github.com/online-ml/river/blob/main/river/ensemble/ewa.py), applied to a different quantity than the one predicted. We assess error in the response model and mix the corresponding control delays. We have not established that a weight is a calibrated probability. The archive grows by one small set of matrices per activation here. No long-duration memory budget has been demonstrated.

The A/B pairs swap shoulder and elbow timing or also exchange the whole [CL703](../cl703_causal_impact/README.md) actuator family. Each stage includes both signs of x and y velocities equally. Body sequence and rendering assistance are fixed by the evaluator. All four bodies are known to the experimenters. This is transfer of timing across simulated offers. It does not show table skill retention, raw visual recognition, new calibration, sustained bouncing or safe deployment. The archive still lost 29 balls off the paddle.

## Checks

```sh
node scripts/continual/timing_recall.cjs | diff - artifacts/cl706_timing_recall/results.json
```

Before scoring, an initial execution detected a numerical solver interface mismatch. The saved code uses the two-argument positive definite solver. Checks include empty transient inputs on each switch, identical first-offer outcomes and errors across memory roles, and normalized weights. Full V8 execution including table reconstruction matched the stored-prior run. No native physics, Node file loading or hardware access.
