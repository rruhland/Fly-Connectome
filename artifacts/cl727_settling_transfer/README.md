# CL727 · Real movement after a stop remains hard to predict

[Protocol](PROTOCOL.md) · [Forward-only analysis](../../scripts/continual/settling_transfer.cjs) · [Results](results.json) · [Public records](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65)

**Do not use this forecast to correct a stroke.** Learning across activations beat starting from scratch by 14% on intervals with unchanged target. But the old response curve anchored at the latest measurement did better, frozen came within 1%, and rotating new axis labels actually improved held error. Predicting zero did best on later holds.

| Mean absolute error, ° | Held | Late held | Changed | First five | All |
|---|---:|---:|---:|---:|---:|
| Continue from R7 | .0863 | .0541 | .0979 | .0851 | .0905 |
| Freeze after R7 | .0872 | .0561 | .0987 | .0849 | .0912 |
| Rotate new labels | .0824 | .0529 | .1065 | .1039 | .0947 |
| Cold then carry | .0889 | .0548 | .1026 | .0985 | .0942 |
| Reset per activation | .1004 | .0658 | .1266 | .1546 | .1113 |
| CL726 command history | .0946 | .0605 | .1260 | .1610 | .1082 |
| CL696 anchored curve | .0775 | .0572 | .1135 | .1085 | .0960 |
| Last displacement | .0971 | .0560 | .1516 | .1511 | .1271 |
| Zero displacement | .1014 | .0525 | .1690 | .2042 | .1335 |

The additional regression uses current position error, the four latest issued increments and three past encoder displacements per pitch axis, with diagonal regularization 0.25. Start with public R7 activations 41–50 and evaluate in order on all eight R8 activations 51–58. Use one prediction per available next sample, 21.85–28.01 ms after receipt. Score before updating on the new read and retain only the regression across independent attempts. The CL726 control trains within each activation. The curve uses the nominal 33 ms interval. Scores average over eligible joint intervals then over activations. Timing, target selection and repeated exposure to these particular logs limit generalization.

Of 591 joint intervals, 258 were held, including 112 late across seven activations. These are per-axis holds. Other joints may be moving. Only six late displacements exceeded 0.10°. Online got the sign of five but missed the +0.17° shoulder reversal after +766 ms on 56. After the last write, all three pitch targets stayed at zero and the shoulder went from +0.26° to −0.26° and back to +0.09°. This is evidence of sampled motion after a stop. Mechanical cause, faster vibration and true paddle motion remain unresolved. No new physical trial. Independent review by postmotion_review.

```sh
node scripts/continual/settling_transfer.cjs | diff - artifacts/cl727_settling_transfer/results.json
```
