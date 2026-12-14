# CL008 · Camera estimates gave the better early warning

[Protocol](PROTOCOL.md) · [Sequential forecasts and input hashes](results.json) · [Code](../../scripts/continual/early_warning.py)

Could the player learn to recognize a vulnerable shot before committing? We started from 61 recorded replies against two earlier opponents and tested on 36 replies across 22 different launches. The early cue came 3–8 control intervals before commitment. Each observed award or fault was revealed after predicting it. We excluded earlier panels that reused TT2260 launch families. The policies generating the records differ, so this measures prediction across changing play. It does not show that replacing a movement helps.

| Predictor | TT2280 Brier | TT2290 Brier | Pooled Brier | Pooled pair ranking |
|---|---:|---:|---:|---:|
| Camera and arm | .284 | .232 | .258 | .675 |
| Camera only | .256 | .200 | .228 | .727 |
| Arm only | .314 | .324 | .319 | .575 |
| Combined frozen | .289 | .267 | .278 | .698 |
| Combined cold | .278 | .252 | .265 | .481 |
| Combined updating on wins | .295 | .296 | .296 | .680 |
| Combined updating on faults | .274 | .213 | .243 | .701 |
| Running frequency | .290 | .260 | .275 | .373 |
| Combined at commitment | .279 | .230 | .254 | .672 |

Lower Brier loss means smaller squared probability error. Ranking is the fraction of success/failure pairs with a higher probability assigned to the success, giving half credit for ties. Scores use actual earned attacks, not openings or an independent streak roster.

**No promotion.** The combined predictor ranked pairs correctly 69.4% and 71.3% of the time on the individual panels. At the specified 0.25 legal probability cutoff it flagged two of 22 actual losses and zero of 14 wins. Updating beat frozen on mean error, but faults alone did better. The small improvement over cold vanished after dropping the best launch. The pooled combined model also lost to cold when giving each launch equal weight. Static camera and body similarity with equal weights is a poor reason to change a stroke.

In an exploratory split, on the first earned reply per launch (22 shots) camera alone scored .212 vs .267 combined. On subsequent replies (14 shots), camera alone scored .254 vs .244 combined. Later shots are selected by earlier success. Do not make a leg-specific rule from these numbers. The next useful distinction is whether feedback can identify a controllable response to a changed movement.

```sh
OPENBLAS_NUM_THREADS=1 python -m scripts.continual.early_warning
python -m pytest -q tests/test_early_warning.py
```
