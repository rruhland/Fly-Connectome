# CL334 · The wrist exercises different directions, but coverage alone fails to explain the drop

[Protocol](PROTOCOL.md) · [Calculation](../../scripts/continual/motor_support.py) · [Results](results.json)

The first 12 commands in each movement generated the table updates. Project the motion onto the two joint combinations with least energy in those commands. For the executed directions use the actual delivered table commands and wrist movements from the supplied-map diagnostic only. Actual delivery is available to the evaluator. Compare different mappings on identical desired increments, with saturation at both command interfaces. Relative error is the norm of the delivered error divided by the norm of the requested commands.

| Measurement | A | B |
|---|---:|---:|
| Table early energy in those directions | 5.7% | 3.5% |
| Rest of table movement | 19.8% | 11.9% |
| Wrist full | 39.8% | 55.2% |
| Wrist first descent | 54.9% | 53.9% |
| Relative error on weak / other wrist directions, table memory | .211 / .282 | .179 / .098 |
| Whole wrist relative error, table memory / identity / opposite | .198 / .240 / .430 | .173 / .274 / .410 |

Using the issued commands also revealed different directions. Early table fractions of 4.8% and 3.1% rose to 38.8% and 50.8% on wrist. Median active delivered command norm on wrist was about one tenth as large as during early table reaches. Direction and scale both change.

**The weak-direction hypothesis missed its gate.** On A the error was smaller in the weak subspace. Most importantly, carrying the table map reduced command error on both panels, yet increased actual rise error. This is a matched command comparison, not a replay of the divergent closed-loop states. For table commands already distorted by clipping, even diagnostic true inversion can exceed a command limit. The wrist comparison has a near-zero supplied error. Run `python -m scripts.continual.motor_support` under CL161 settings. CPU 0.30 seconds after imports.
