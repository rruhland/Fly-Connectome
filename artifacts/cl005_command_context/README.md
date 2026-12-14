# CL005 · Command size protects the table prediction, with limited transfer

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/command_context.py) · [Individual results](results.json)

A small requested joint displacement selected a rapidly adapting copy of the table equations. Larger commands used the original, slower-updating copy. Both learned from the following encoder reading without a task label. Each copy has ten coefficients and twenty inverse precision entries. The cut at 0.01976 radians came from the geometric midpoint of the two CL003 command levels. No threshold fitting.

After table practice, the learner observed the first 60 active transitions on each of seven archived [TT1970 and TT1972](../tt1970_wrist_chain/README.md) wrist-only drops, independently from the same table state. It kept its updates when predicting the consequences of recorded table movements. All comparisons share the same actions. No evaluator-only values, bounce training examples or task identifiers went into the response predictor.

| Mean absolute error, mrad | Command size | Global fast | Frozen | Reverse selection | Both cold | Small movement model cold |
|---|---:|---:|---:|---:|---:|---:|
| First bounce movement | 0.434 | 0.434 | 0.434 | 0.434 | 2.495 | 1.568 |
| First five | 1.544 | 1.606 | 1.517 | 1.483 | 2.079 | 1.340 |
| Movements 6–60 | 1.422 | 1.412 | 1.661 | 1.598 | 1.388 | 1.405 |
| Table, 1,205 active steps across 24 starts | 7.518 | 17.194 | 7.226 | 10.541 | 18.761 | 7.610 |
| Table, 19 matched three-step contrasts | 11.987 | 29.198 | 11.979 | 21.732 | 22.366 | 11.987 |

**Retention screen passed on average.** Later wrist prediction improved by 14.4% vs frozen, improving on five of seven releases. Omitting the best release still saved 0.177 mrad on average. On returning to table movements the ordinary error rose 4.03% and the paired error rose 0.07%. Two releases exceeded 5% regression on ordinary movements. The fast copy handled 389 of 420 active wrist commands, 3.24% of ordinary table commands and zero of the paired table commands. Thus paired retention mainly reflects isolation. The global fast control learned similarly on wrist movements while damaging both table measures.

**The transfer screen failed.** The table prior helped on the first movement. Starting just the small-motion model cold beat it on both the first five and later wrist steps. Initializing both copies cold also did better later. The predictor preserved knowledge, but applying the same prior everywhere did not reliably accelerate adaptation. These are predictions only. No extra legal returns, skill acquisition or actual ball bounces can be credited to the new mechanism.

Run from the repository root with NumPy and pytest.

```sh
OPENBLAS_NUM_THREADS=1 python -m scripts.continual.command_context
python -m pytest -q tests/test_command_context.py
```
