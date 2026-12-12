# Can a small set of coefficients express the teacher's rescue?

**A 40-value cosine representation retained 16 of the teacher's 18 physical rescues in rehearsal.** It also retained 19 of the 20 opening controls. The representation is supplied for each case. No controller had to predict it.

| Nominal TT670 movement on 44 cases | Legal | Of 18 coach repairs | Of 20 earlier controls |
|---|---:|---:|---:|
| TT708 unchanged | 22 | 2 | 19 |
| Full teacher feedback representation | 35 | 14 | 20 |
| Teacher preparation, ordinary finish | 33 | 10 | 20 |
| Ordinary preparation, teacher finish | 31 | 10 | 18 |
| 8 principal components | 24 | 7 | 16 |
| 16 principal components | 31 | 12 | 19 |
| 32 principal components | 35 | 14 | 19 |
| 20 cosine coefficients | 31 | 14 | 17 |
| 40 cosine coefficients | 35 | 16 | 19 |
| 60 cosine coefficients | 37 | 16 | 20 |

The teacher controls 20 ticks. For each tick, add the TT655 feedback matrix times the teacher's observed state to the issued joint rate. A held reference has zero rate. Fit principal components on 960 distinct earlier TT476 movements. For the cosine alternative take the first four coefficients per active joint in each half using the orthonormal discrete cosine transform. After decoding subtract feedback from the currently sensed state. This lets the same movement respond to deviations throughout.

The unchanged simulation matched 40 of 44 native outcomes and the full teacher matched 39. Three of the 18 repaired arrivals were legal with full teacher feedback and failed with each individual half replaced. The 40-value representation was the smallest to pass the criteria for [native testing](../tt741_code_fidelity/README.md). Preparation cost 2.6 CPU seconds, rehearsal 15.6 seconds. This surrogate uses the original optical history through +10 even when early commands change.

Related work includes [FAST frequency-domain action compression](https://arxiv.org/abs/2501.09747) and its [OpenPI tokenizer interface](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/tokenizer.py#L51). This implementation keeps continuous coefficients for the pre-feedback commands. It uses no token vocabulary or neural training. The [MP_PyTorch ProMP fitting implementation](https://github.com/ALRhub/MP_PyTorch/blob/main/mp_pytorch/mp/promp.py#L376-L445) shows a related way to fit a movement basis by solving for parameters.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt740_movement_code.py)

```bash
python -m scripts.experimental.tt740_movement_code run
```
