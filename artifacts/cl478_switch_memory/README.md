# CL478 · Failed returns tell the next skill when the tool changed

[Watch the matched drops](first-drops.mp4) · [Plan](PROTOCOL.md) · [Memory](../../scripts/continual/switch_memory.py) · [Grader](../../scripts/continual/switch_memory_score.py) · [Evidence](results.json) · [Tests](../../tests/test_tool_coordinates.py) · [Spectator replay](../../scripts/continual/tool_transfer_film.py)

Use one recorded table observation per launch in CL370 order. Switch from nominal to positive roll, negative, positive and nominal again without giving the estimator a switch flag. The table actions were recorded earlier and stay fixed. The first two switches deliberately begin with two readable contacted faults each. After those two observations, branch into independent native [CL477](../cl477_failed_transfer/README.md) drops. No experience from those drops enters the stream. Each motor starts from the table checkpoint with the one transferred number. Timing, clearance, score and independent reissue checks are as in CL460. The grader recomputes both estimates on truncated prefixes to verify that later data cannot affect earlier actions.

| Tool memory | Mean absolute angle error over 24 readings | +6.303° flights | −6.303° flights |
|---|---:|---:|---:|
| All readable contacts, mixture | 0.143° | 5* | 5 |
| Legal contacts only, mixture | 2.232° | 1 | 1 |
| Latest readable contact | 0.330° | 5 | 6 |
| Median of five | 3.135° | 1 | 1 |
| Mixture, translated posture alone | 0.143° | 2 | 2 |
| No correction, CL477 | — | 1 | 1 |
| One same-tool success, CL477 | — | 6 | 12 |

*Still active at the six-second cap. The sixth flight did not qualify. A subsequent successful flight never repairs the count. The one-success comparison has already seen a shot on the current tool. The wins-only model has no such experience after these two switches.

The mixture inferred +6.116° and −6.143°, while the wins-only learner retained −0.046° and +6.333°. The issued commands differed immediately. Ball feedback changed the first command relative to posture alone at tick 10 on both. On the first observation after each return to a previous tool the mixture missed by 0.199° and 0.217°. This shows rapid re-estimation. It does not isolate recall from a newly informative observation. On the negative tool, latest and mixture differed by only .009° but the commands diverged on tick 28. **Retain readable failures. Stop the mixture as a motor improvement.** The latest measurement is a strong and inexpensive control. The trials give no independent evidence about a random switch or whether a physical tool persists from one game to the next.

## Method and sources

[Gregory Gundersen's implementation](https://github.com/gwgundersen/bocd/blob/master/bocd.py) of [Adams and MacKay's Bayesian online changepoint detection](https://arxiv.org/abs/0710.3742) maintains a distribution over the number of samples since a change. Here each incoming reading first branches into a new tool and every continuing hypothesis. Condition each Gaussian on the measurement and emit the probability-weighted mean immediately. No reset or action threshold. Skip missing readings. The 10% change probability, 8° prior and .75° observation scale are design choices informed by development data. These hypotheses describe a changing scalar, without inferring whether the observation belongs to body, ball or lens.

Use CL460 settings and `python -m scripts.continual.native_batch switch_memory 1 2` then `python -m scripts.continual.switch_memory_score`. The inherited runner prints CL477's unused single-fault reading at setup. The scored estimates come from the stream and are checked against every command. Render with `python -m scripts.continual.tool_transfer_film` after CL477 and CL478. The video shows spectator views of the native actions at half speed, with a ball marker, and freezes each view at its end. No registered camera data is exported. Primary, 105.98 worker CPU seconds.
