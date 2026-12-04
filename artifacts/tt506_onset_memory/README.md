# TT506 · Remember where a live decision began

TT503 recovers the teacher's cheap learned controllers exactly and allocates a separate current-observation readout to each of five possible update clocks. TT506 leaves that arm unchanged on the first clock of the decision and outside the decision window. On the remaining four clocks it also sees where the ball and arm were at onset, how the encoders and actuator-reference lag have actually changed, and how the observed flight departed from the onset packet. All of those signals have already occurred when a command is issued.

The extra information changes which 60 demonstrated current corrections enter the same local affine solve. It never stores what movement the teacher chose, generates an ahead-of-time reference, retrieves a future tape action, or runs a planning search. The arm still emits one bounded signed joint command from each new stereo and encoder packet. Incomplete public history falls back to ordinary TT503. This tests memory tied to a known causal decision boundary, not TT496's elastic unsegmented optical history or TT499's generic predictive-state readout. [Registered protocol](protocol.json) · [Fit coverage](fit.json)

## Does the memory change the readout as intended?

The original 12 demonstrations include 117,026 public clocks. TT506 reconstructs all 4,853 actual decision onsets from the original public opportunity law. It attaches measured post-onset movement to 17,613 clocks. The oracle search time is checked after reconstruction, not used as a learner input.

In release-excluded teacher replay, 3,776 sampled first-clock commands reproduced TT503 exactly. Memory changed at least one normalized joint rate by more than .03 on 4,411 of 5,650 later samples. The release-average final-eight paid-contact motor RMS improved only from .3891 to .3861. Strong opposing-direction errors on that slice went from 2,407 to 2,423 of 13,464 axes. Neither change establishes native improvement.

The cohort used for current corrections did become more stable across successive clocks. On the last age transition, the shared weight on the same archived opportunities increased from 61.1% to 67.0%, and the highest-weight opportunity persisted on 39.0% versus 46.2% of cases. This confirms a real change in what the readout uses without inferring that the repeated motions were better. [Release-excluded commands](diagnostic.json) · [Neighbor-cohort audit](coherence.json)

## Complete native play

The remembered onset helped some unfamiliar points but did not preserve previous rally lengths. On 12 fresh streams the median rose from TT503's 1.5 to 2, with two fewer failed openings and one fewer total legal return. On the six older paid controls, its typical score was unchanged but it lost ten total legal returns, including two large regressions. Keep TT503 unchanged as the incumbent.

| Complete streams | TT487 | TT503 phased | TT506 onset memory |
|---|---:|---:|---:|
| Fresh legal / powered | 25 / 25 | 38 / 38 | 37 / 37 |
| Fresh median / zeros | 1.5 / 4 | 1.5 / 6 | 2 / 4 |
| Fresh playable opening awards | 8 / 12 | 6 / 12 | 8 / 12 |
| Fresh compact / lateral medians | 3 / 0.5 | 2 / 1.5 | 1.5 / 2.5 |
| Older legal / powered | 23 / 22 | 46 / 45 | 36 / 36 |
| Older median / zeros | 3.5 / 2 | 4.5 / 0 | 4.5 / 0 |
| Older playable opening awards | 4 / 6 | 6 / 6 | 6 / 6 |

TT503 and memory received all 12 exact fresh opening balls. The third control's bounce differed only at floating-point precision on 11724. Memory preserved all six paid TT503 openings and rescued exact touched faults on 13692 and 7948. These had already paid under TT487. It extended 9052 from four to 15, but shortened 10828 from 12 to five and 8300 from 11 to two. Four starts lengthened, three shortened, and five tied. The median **paired change** was zero. On the older panel memory retained both earlier coverage gains. It extended 15571 from three to 13 and 5907 from four to 11, but shortened 3379 from 23 to five and 5555 from nine to two. TT503's prior legal winner on 5555 received full credit and its count carried into a new natural point. No fresh match needed another serve.

The native assessment compared both controllers on every actual public packet of the running memory arm. TT506 reproduced 374 of 374 first-clock commands and 7,258 of 7,258 out-of-window commands exactly. Later in the window, 1,082 of 1,483 commands differed by more than .03 on a joint. The effect is specifically inside the decision window, though the resulting legal departures induce different physical later replies. Neither a shorter point nor a longer point after changed first departure alone proves forgetting or learning an identical later receipt. Independent signed replay exactly reproduced all physical events and placements of the largest gain and loss, 9052 and 8300. Their four tapes passed 27,720 geometry checks with zero penetrations. [Native scores and same-arm audit](results.json) · [Independent replay](native-pairs.json) · [Before reset checks](sentinel-before.json) · [After reset checks](sentinel-after.json)

## Reproduce

Use the existing native environment with single-thread BLAS. Run each command in a clean process. The optional replay runs the recorded signed controls with no near-side controller.

```sh
python -m scripts.experimental.tt506_onset_memory fit
python -m scripts.experimental.tt506_onset_grade --core 3
python -m scripts.experimental.tt506_onset_coherence --core 3
python -m scripts.experimental.tt506_onset_assessment play --core 3
python -m scripts.experimental.tt506_onset_assessment prove
```
