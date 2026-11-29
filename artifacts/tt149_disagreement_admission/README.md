# Should a second camera belief admit an ordinary rejected joint path?

TT146's fixed-horizontal optical hypothesis could tell the paid and unscored paths apart on 3431, but the ordinary model rejected the paying path before reranking. TT149 tests admission instead. It leaves the original 30 Hz camera input, frozen acquired motor bank, 28-way primary joint cloud and normal actuator constraints intact. Only a path already generated in that cloud can receive a second look. Unlike the paid-option portfolio, the test neither retrieves a prewritten path associated with a release nor switches motor books. Unlike step-level value learning, it compares physically attainable full signed motor paths under two simultaneous observed hypotheses. [Source ages, fixed assignment and spending rule](protocol.json)

The first stage uses five naturally missed arrivals and two routine controls from the later 24 assigned TT75 comparison points. They are release-disjoint from 3431, 5530, and the first eight optical calibration releases. The misses span the first and eighth offers, projected reach heights of 0.972–1.074 m, lateral offsets of 0.7–16.4 cm, and longitudinal arrival speeds of 2.60–4.14 m/s. Two genuinely different missed releases are reserved for a later test. The cached optical and encoder histories and the original issued commands recover the previously attained start exactly. The acquisition probes do not use an archived future command, release ID, true ball state or upcoming opponent target as a selection input. [Complete physical-prefix and simulation receipt](forks.json.gz)

Both beliefs score the very same signed rate schedule with the same nominal body, contact equations, original spin, and paired optical perturbation settings. The extra hypothesis uses dense horizontal p/v while keeping the legacy vertical estimate. A physical probe would be allowed only if a nominally illegal action looked legal under that hypothesis and one perturbation, and the original incumbent did not have support under both beliefs. The matching alternative instead ranks the same nominally rejected plans by the original model. A qualification requires real matched legal arrivals, ordinary TT37 replies, at least two release-distinct rescues unique to horizontal admission, and no lost routine. The labels do not count modeled contacts or the factual earlier stroke. No policy changes on a stable incumbent.

## The first screen spent no real alternate strokes

Across 196 original proposals, the nominal and horizontal central tests agreed on 191. Three were illegal-to-legal and two went the other way. Only two newly legal plans had horizontal perturbation support. They occurred on 12116 and 12246, where the newly generated nominal incumbent also survived both beliefs. None of the seven windows licensed a new stroke. Both routine paths were preserved by abstention. This tests permission and evidence only, not whether the unissued controls could return the ball.

The first screen used 2,456 exact previously executed native prefix controls, 4,919 archived crop packets, 1,218 logical private verification candidates, and 26.33 CPU seconds. There was no new dense camera capture. The ordinary cloud-generation work is in that CPU total and is additional to the fixed verification count. The sealed transfer threshold remained closed.

## Actually issuing the two guarded ambiguities did not improve the outcome

A distinct diagnostic compared the withheld extra candidate and the freshly recomputed ordinary incumbent on those two original attained physical states. Both tape clouds were reconstructed to their earlier candidate hashes. In both cases, the newly generated ordinary actuator path was already different from the factual earlier dense-actor path at the first new control, ticks 751 and 76, so the archived result is not counted as the ordinary comparison. The actual matched suffixes reproduce the far contact and near bounce before either changed stroke. [Locked ambiguity diagnosis](ambiguity.protocol.json) · [Actual commands and peer replies](ambiguity.json.gz)

| Real same-ball diagnostic | Thirty-Hz incumbent, own / TT37 | Horizontal admission, own / TT37 |
|---|---:|---:|
| 12116, archived natural miss | 0 / 0 | 0 / 0 |
| 12246, archived routine return | 1 / 1 | 1 / 1 |

On 12116 both contacted near the rim, at 74.5 and 75.9 mm. The incumbent ended in a fixture fault and the alternative in its own half. On 12246 the actual contacts were 43.1 and 65.6 mm. The initial horizontal branch stopped after 104 ticks while the TT37 reply was in flight, so the raw zero far count was censored. Extending exactly the same zero-rate hold by four actual ticks reproduced all preceding controls and physical events and observed the legal far return. The corrected comparison contains 2,041 unique branch CAD samples with zero penetrations. The replay of the completed prefix is charged separately from the four additional controls. An earlier completion call used a noncanonical event comparison and raised after a bounded replay. Its score is not counted, and its additional work is bounded above by 316 native controls.

The two tactical counterfactuals were resolved with no advantage in either side's legal returns. They neither establish that the routine guard will always succeed nor isolate whether an earlier control could rescue 12116. No learned admission endorsement was installed. The later physically different held arrivals 12866 and 5212 remain sealed and unissued.

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt149_disagreement_admission seal
nice -n 6 python -m scripts.experimental.tt149_disagreement_admission practice
python -m scripts.experimental.tt149_disagreement_admission seal-ambiguity
nice -n 6 python -m scripts.experimental.tt149_disagreement_admission ambiguity
nice -n 6 python -m scripts.experimental.tt149_disagreement_admission complete-suffix
python -m pytest -q tests/test_tt149_disagreement_admission.py
```
