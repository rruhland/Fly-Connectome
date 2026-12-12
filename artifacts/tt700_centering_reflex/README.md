# A learned reflex for off-center strokes

**One shared correction map worked best.** The contextual variant failed its comparison and stops here. Freeze the exploratory pooled control for [a separate physical test](../tt701_native_centering/README.md).

| TT568 modeled, 22 flagged shots | Legal | Gains | Losses | Mean closest distance | Good setups |
|---|---:|---:|---:|---:|---:|
| TT655 | 11 | 0 | 0 | 74.7 mm | 6 |
| Local inverse | 15 | 5 | 1 | 69.1 mm | 7 |
| Pooled inverse | 16 | 5 | 0 | 70.4 mm | 8 |
| Reversed local | 7 | 1 | 5 | 81.9 mm | 4 |

With the body response learned from earlier interventions, practice changing each joint drive for two controls at a time, in both directions. The estimated effects on tangential offset and departure velocity teach a regularized inverse for each of 620 earlier approaches. The local controller averages 32 nearby inverses, the pooled controller averages all 620. At execution the TT699 forecast of one TT655 command activates the correction at a predicted radius of 60 mm, aiming for 40 mm. The change is capped at .38 per drive and the commanded rates still obey the original limits. There is no search at execution.

The other 126 shots stay identical by construction. Fitting took 0.80 CPU seconds after loading, including 31,000 changed movements projected in the learned arm model. Nominal grading of flagged shots took 1.94 seconds. Neither new transfer results nor native outcomes were used for choosing the pooled control.

[Protocol](protocol.json) · [Practice](practice.json) · [Model](reflex.npz) · [Implementation](../../scripts/experimental/tt700_centering_reflex.py)

```bash
python -m scripts.experimental.tt700_centering_reflex design
python -m scripts.experimental.tt700_centering_reflex practice
```
