# CL041 · Predicting an unplayed lift from ordinary swings

[Plan](PROTOCOL.md) · [Learner](../../scripts/continual/rate_memory.py) · [Scores and predictions](results.json) · [Matched trials](../cl040_authority/README.md)

**Experience helped after a switch. The advantage from continued updates was small.** Predict the signed change in blade height if we ask for a 60 mm lift. Using only earlier unmodified swings, estimate how quickly each joint can actually follow its commands. Choose per-joint limits from the twelve nearest earlier optical contexts. Integrate both proposed command sequences from the same public reference and joint angles. Convert estimates to height using the learned TT1065 optical arm model at the matched pre-contact tick. The player gets no alternative-action measurement for learning. The independent target uses both recorded encoder traces with the same optical model. This predicts a measured movement change, without choosing a different action or claiming any game reward.

Start with 83 upper TT2052 examples. Evaluate on 27 upper rapid approaches across 21 disjoint launches. All errors are mean absolute differences in mm. Original probes use frozen memory on the same 83 inputs before and after the switch. Reset's first probe precedes resetting.

| Update | First five | All rapid | Reversals detected of 20 | False alarms of 7 | Original probes before → after |
|---|---:|---:|---:|---:|---:|
| Carry | 20.08 | 20.71 | 19 | 2 | 33.54 → 35.02 |
| Frozen | 23.87 | 21.67 | 20 | 3 | 33.54 → 33.54 |
| Reset | 38.18 | 30.12 | 16 | 4 | 33.54 → 30.75 |
| Wins only | 22.29 | 24.36 | 20 | 2 | 39.62 → 38.68 |
| Faults only | 19.40 | 26.11 | 18 | 3 | 31.91 → 32.65 |
| Global | 18.27 | 26.23 | 18 | 2 | 38.66 → 28.49 |
| Constant cap | 79.09 | 62.35 | 7 | 0 | 53.07 → 53.07 |
| Follow references exactly | 104.66 | 85.62 | 0 | 0 | 55.78 → 55.78 |

Carry cut rapid error by 31.2% relative to reset, but only 4.4% relative to frozen, missing the required 10%. Removing its most favorable launch leaves 7.11 mm advantage over reset and just 0.08 mm over frozen. The original probes degraded by 4.4%. Retain the result as evidence for acquired body calibration. Do not advance to a live player. The high prevalence of reversals makes sign accuracy alone misleading. Always predicting a reversal would correctly classify 20 of 27, compared with 24 for carry and 25 for wins only. The archives are development examples.

The score took about 0.27 CPU seconds. Every reconstructed reference through the measurement agreed with the stored reference. Tests perturb current and future labels and tracking losses and verify that earlier decisions are unchanged.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.rate_memory
.venv/bin/python -m pytest -q tests/test_rate_memory.py
```
