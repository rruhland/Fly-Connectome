# CL1089 · How much room is left after the successful strike?

[Protocol](PROTOCOL.md) · [Physical forks](../../scripts/continual/third_space.py) · [Actuator](../../scripts/continual/third_space.cjs) · [Results](results.json)

[CL1086 early](../cl1086_early_request/README.md) scored an active second on 11 of 32 drops and an active pair on one. Test recovery only on those eleven. First reproduce the complete uninterrupted player history, then fork the physical state to try the same thirteen bounded diagnostic movements as [CL1085](../cl1085_stroke_space/README.md). Keep pan and roll at their prior references and enforce relative and absolute joint limits. Count a pair only when both active strikes survive the same intervention.

| Fork boundary | Median time relative to second collision | Remaining upward travel in counts | Retain second and make third contact | Active pair | Pair plus fourth touch |
|---|---:|---:|---:|---:|---:|
| First approach to the second with ≤2 exchanges left after one observed flight | 58 ms before | 42 | 8 | 1 | 1 |
| First subsequent rebound forecast | 25 ms after | 21 | 8 | 1 | 1 |

Each count in the last three columns allows the best branch for that release. Remaining travel is the median sum over three pitch axes. One exchange can command up to 24 counts in total. Time is measured against the original second impact. Interventions can change the collision itself. At either boundary each of the eleven retained the second on at least one branch. Early lowering at full rate for two exchanges preserved it on only three. Its smoother variant preserved four.

**Only 108022 sustained an active pair, the existing win.** On the seven other releases with another collision, the best third rise after retaining the second was 33.46 mm across both boundaries. Three had no third collision while retaining an active second. Changing only the last part of an otherwise successful strike did not recover the missing pairs. This does not establish a physical limit. The intervention family is small, synchronized and open loop. Other earlier motions, orientations or independently timed joints could change the result.

Run `python -m scripts.continual.third_space` with the CL1086 environment. Successful diagnostic 97.09 CPU seconds including Node. No player change, new releases, or hardware trial.
