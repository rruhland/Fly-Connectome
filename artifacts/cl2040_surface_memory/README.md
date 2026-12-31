# CL2040 · Recognizing a returning racket from real impact measurements

**Remembering old conditions reduced normal exit-speed error from 0.214 to 0.201 m/s.** A frozen common speed law gave 0.348 m/s. On the first surprise after an unannounced swap, memory made the forecast *worse*. The gain came from recognizing the new surface quickly once outcomes became available. This is evidence of transfer across contact conditions, measured separately from any control task.

[Protocol](PROTOCOL.md) · [Inputs locked before opening test files](lock.json) · [Results](summary.json) · [Prediction](../../scripts/continual/surface_memory40.py) · [Study](../../scripts/continual/surface_memory40_check.py) · [Tests](../../tests/test_surface_memory40.py) · [Checksums](files.sha256)

## Source and design

Thomas Gossard, [Learning Racket-Ball Bounce Dynamics Across Diverse Rubbers for Robotic Table Tennis](https://arxiv.org/abs/2604.11349), 2026. [Public data release](https://github.com/gossardt/tt_rackets/tree/159c6f040dd7832570b537b3b5fd00a97fc28c15). The authors' acquisition protocol supplies the measurements. We constructed our own transfer question and learner. This is a new evaluation on their published split. No third-party model or code was run.

Cross-fit five exclusions, each leaving two entire configurations out. Learn a common dependence on incoming normal and lateral velocity on the other eight configurations. Predict the next rebound before observing the outgoing velocity. A 321-point distribution tracks additions to the normal speed ratio. At each observation mix the current belief with 8% restart probability, score the residual with a heavy-tailed density and accumulate the posterior as evidence for future restarts. No changes are announced. The forgetting comparison retains the current belief and omits the historical component on restart. No gradient training.

The incoming speeds were already estimated in racket coordinates. We presented separate **physical** impact measurements in **synthetic** alternating blocks of 16 target and 12 intervening shots. Swap roles in independent histories, scoring each held-out target event once. The intervening shots come from the opposite stream and are not additional independent measurements. All 2,775 predictions were independently reissued from only the velocities. No exact duplicate events among or between the fixed train and test splits.

| Target impacts | Count | Frozen | Fast update | No stored contexts | With stored contexts |
|---|---:|---:|---:|---:|---:|
| All | 1,623 | .348 | .228 | .214 | .201 |
| First four, excluding the first ever | 30 | .338 | .214 | .211 | .210 |
| First on returning to a surface | 96 | .372 | .707 | .690 | .684 |
| Next three on that surface | 288 | .357 | .266 | .245 | .205 |
| All after first when returning | 1,367 | .348 | .199 | .185 | .169 |
| Excluding offensive vs anti-spin pair | 1,266 | .243 | .198 | .192 | .182 |

Mean absolute normal exit-speed error in m/s. The full model beat pooled frozen and all three additive updates on three of five excluded pairs. A cumulative additive update did better on 2+6 and 3+5. Against the pooled model 1,099 individual predictions improved and 514 worsened. In the results each comparator's `improved` and `worse` count advantages and disadvantages of the full model relative to that comparator. The measured incoming normal speeds in the test set were 3.43–11.59 m/s. The presented monitor does not see spin. Adding measured spin to the separate frozen lateral diagnostic reduced lateral error from 2.421 to .711 m/s. Treat unobserved spin as a major limitation.

The Desk learner has delayed and incomplete optical marks and much slower impacts. Transfer the **update rule** to the Desk problem and measure powered returns. Do not insert these measured high-speed parameters as a Desk calibration. This did not operate a robot, verify a physical bounce or improve a match score.

## Reproduce

Use the [CL1725 environment](../cl1725_preparation_effect/README.md). Obtain just the official `data/train` and `data/test` CSVs under a directory called `/tmp/tt_rackets` from the linked commit. The lock and report give Git blob IDs and SHA-256 digests. In a copy with the generated lock and summary absent, run

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_surface_memory40.py
.venv/bin/python -m scripts.continual.surface_memory40_check lock /tmp/tt_rackets
.venv/bin/python -m scripts.continual.surface_memory40_check run /tmp/tt_rackets
```
