# Can nominal alternatives teach which memories transfer?

**Stop this readout.** The learner selected a nominally legal motion on 40/55 arrivals. The unchanged three-hit mean reached 35/55. Shuffled training reached 32/55. Within 49 arrivals containing both legal and failed alternatives, the value estimate ranked the legal alternative above the fault only 57.0% of the time, below the required 60%. No live player was commissioned.

At the public cue ten ticks into a stroke, retrieve seven different demonstrations. The training teacher grades the seven individual movements, their 21 pair means and the original nearest-three mean, using each movement's full joint-reference continuation. For each of 55 TT623 observations the original mean exactly repeated its earlier nominal label and matched the earlier loss to tolerance. There were 882 nominal successes in 1,595 training trials. Fifty of the 55 arrivals had some nominally legal option. All action labels for each original release remain in the same fold. The 55 arrivals represent 36 release groups, including repeated offers. These are estimates from a training model and counts on familiar development cases.

An extremely randomized tree ensemble fits a weighted combination of legal outcome (80%) and bounded loss preference (20%). The descriptors include current and retrieved public observation differences, spread among source packets, current joint movement and several requested reference displacements. When choosing by the predicted value, the readout gained eight and lost three compared with the fixed mean. Permuting reward within each training arrival gained two and lost five. Cross-validation ordered legal above failed at 51.4% with permutation. The loss of three existing successes and poor ordering discourage broad installation.

The collection used 97.4 CPU seconds, of which 20.2 were the batched nominal trials. Each approach is replayed once, including camera reconstruction. No simulator state is supplied as a feature.

[Protocol](protocol.json) · [Results](summary.json) · [Training](../../scripts/experimental/tt624_demonstration_value.py) · [Held predictions](../../scripts/experimental/tt624_report.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt624_demonstration_value "$i" & done
wait
python -m scripts.experimental.tt624_report
```
