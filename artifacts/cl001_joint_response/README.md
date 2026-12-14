# CL001 · Table experience helps at first, then adaptation stalls

[Predeclared comparison](PROTOCOL.md) · [Individual launches and coefficients](results.json) · [Model](../../scripts/continual/joint_response.py) · [Evaluation](../../scripts/continual/response_screen.py)

A five-joint linear response model observed 976 public transitions in 25 legal and 12 failed strokes from 12 [TT2260](../tt2260_low_after_high/README.md) starts. On new launches we evaluated the difference between six predefined actions on identical inputs before updating from just the first one. This uses recorded [TT2321](../tt2321_body_samples/protocol.json) practice, with one repeated launch removed. On eight wrist-only drops with changed dynamics, each predictor started again from its table experience. Each saw the same commands from the existing designed bounce controller. The predictor never saw the physics, future readings or alternative outcomes when updating.

| Mean absolute error in milliradians | Carry | Frozen | Cold | Fixed half-error | Zero change |
|---|---:|---:|---:|---:|---:|
| Rapid, first 5 launches | 12.986 | 13.007 | 23.442 | 34.710 | 13.293 |
| Rapid, all 19 | 11.911 | 11.979 | 15.153 | 31.754 | 16.182 |
| Deep, first 5 launches | 13.023 | 13.017 | 27.873 | 27.357 | 22.449 |
| Deep, all 43 | 10.840 | 10.708 | 15.526 | 29.088 | 18.930 |
| Wrist, first active step | 0.450 | 0.450 | 1.949 | 1.949 | 0.873 |
| Wrist, first 5 active steps | 1.757 | 1.757 | 1.957 | 1.937 | 2.163 |
| Wrist, first 60 active steps | 1.629 | 1.629 | 1.502 | 1.589 | 2.514 |

**All three online gates failed.** On early table groups carry reduced error 44.6% and 53.3% vs cold, but only +0.16% and −0.05% vs frozen. The first rapid launch was predicted worse than assuming no action difference. Across all launches the shuffled alternatives produced errors of 26.46 and 28.44. This supports some command specificity. Rapid and deep measure differences at three ticks. Wrist measures next-step increment on a different movement scale. Do not compare their magnitudes directly.

The source trained on faults alone predicted rapid and deep changes at 10.88 and 10.62 vs 14.59 and 12.97 for wins alone. Wins alone had lower early wrist error (1.64 vs 1.84). The two sources differed in trajectories and sample count. These contrasts do not identify a causal effect of the reward sign.

The wrist prior's mean early leverage was below 0.00006 on each release. Small movements have little influence on a least-squares fit dominated by large prior movements. Test whether transporting the prior mean separately from certainty improves adaptation under changes. No controller promotion, fresh games or claims about legal returns, physical performance or acquisition of a new skill.

Run from repository root with NumPy and pytest installed.

```sh
OPENBLAS_NUM_THREADS=1 python -m scripts.continual.response_screen
python -m pytest -q tests/test_continual_response.py
```
