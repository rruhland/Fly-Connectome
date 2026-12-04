# TT509 · Teach a direct arm how to recover from its own kind of error

The **teacher** recovered from the deliberate errors and earned substantially longer practice rallies. The **frozen pupil** taught on those recoveries had a slightly higher median on eight fresh points, but lower totals and fewer longer points than the unchanged TT503 pupil. It did not beat the matched clean instruction on fresh total or old-control total. Keep the original entrant for fresh play. No new pulse-strength variants were evaluated. [Complete held scoreboard](results.json)

| Complete points | Unchanged TT503 | Matched clean instruction | Matched perturbed instruction |
| --- | ---: | ---: | ---: |
| Fresh 8 legal / powered | 47 / 47 | 28 / 28 | 25 / 25 |
| Fresh median / at least five | 3 / 3 | 2 / 3 | 3.5 / 2 |
| Fresh longest point | 21 | 10 | 6 |
| Prior paid 4 legal / powered | 17 / 17 | 33 / 33 | 31 / 31 |
| Prior median / at least five | 3.5 / 2 | 5 / 2 | 7 / 3 |

All eight fresh starts finished in every role. All three returned the same seven playable openings and had the same one no-feed start. Relative to clean, the perturbed pupil lengthened three fresh points, tied two and shortened three. It physically differed by more than .025 normalized units on at least one axis on **737 common-clock controls**, but neither direction of payment flipped on the **12 bit-identical incoming balls** common to those two fresh roles. The median changes reflect what happened after their different legal departures and subsequent opponent responses, not turning a previously missed opening into a hit.

Both new fits retained all four previously paid openings, also without changing paid status on any bit-identical comparison. Old lateral 12419 went from 2 to 13 answered returns with the perturbed readout, while old compact 14531 went from 8 to 21 after clean practice and to 5 after disturbed practice. These are complementary fulfilled points, not evidence for promoting one new bank. On the less familiar starts the longest unchanged point fell from 21 to 6 after the perturbed lessons. The same-window labels demonstrate actual recoverable errors, but that alone does not establish the direct readout can continue paying on the new arrivals it induces.

## Physical lesson and matched dose

The test uses the exact six first TT507 practice cards, the same frozen TT503 pupil and teacher, the original public teaching schedule and the same native TT478 opponent. Clean practice is the existing immutable TT507 tape. The perturbed arm gets a small physically enacted error on at most two early teacher-owned receipts per point and two clocks per receipt. It still sees only RGB, encoders and the actual last issued reference. [Allocation and stopping rules](protocol.json)

At an early accepted teaching lease the perturbation moves the actual issued command a quarter of the way from the teacher's simultaneous signed command toward the pupil's proposal on the same measured body and camera state. The largest allowed difference is .16 in normalized issued-rate units on any joint. This is a physical error proxy based on the pupil's proposal, not a second pupil trajectory. Its direction and scale vary with the observed state. It is distinct from globally adding correlated joint noise, which shortened the teacher's actual TT398 practice and did not improve held play. [Original DART paper](https://proceedings.mlr.press/v78/laskey17a.html) · [Earlier noisy course](../tt398_noisy_teacher/README.md)

The first three starts passed the prespecified physical gate. The first pupil-owned opening failed in both courses before any coach perturbation, and stays in the denominator. On the next two starts, the physical controls, optical estimate and encoder pose matched before the first intervention, and the real arm differed by 5.09 and 8.09 mrad L2 five clocks later. Four disturbed receptions were legally returned and physically answered after an actual subsequent teacher replan. Invalid, unpaid or unplayed perturbations are not converted into lesson labels. [Commissioning receipts](commissioning.json)

Each course preserves the original TT503 key/phase bank, and only appends eligible **issued guidance after a subsequent real replan** on an actually earned receive. The perturbation ticks themselves, held old trajectory after a pulse without another search, and unrealized clean teacher intentions are not targets. Marker-only clean trigger windows are found with the same public schedule as treatment, without changing the known clean tape. New clocks are matched by release and public phase age before adding them to the five unchanged heads. This compares equal data counts but does not artificially equalize attendance, failures or later physical ball trajectories.

| Six matched practice points | Clean TT507 | Perturbed TT509 |
| --- | ---: | ---: |
| Legal near returns | 37 | 60 |
| Reached 12 actual powered answers before censoring | 2 / 6 | 5 / 6 |
| Paid and answered target receipts after an actual teacher replan | 9 | 10 |
| Eligible issued teaching clocks before dose matching | 102 | 123 |
| Added labels retained in each learner | 102 | 102 |
| Physical worker CPU seconds | 102.2 | 167.9 |

Twenty actual inputs were disturbed across the ten receipts. On the first pulse of each of five releases, exact paired camera and joint observations differentiated only after the action. Real encoder changes after five clocks ranged from 5.09 to 11.90 mrad L2. The 102 labels per learner came from five releases and included 62 lateral and 40 compact clocks, split 25/23/20/18/16 across the five public ages. No candidate-positive rows came from the unused early failure. The teacher's different, longer realized points are not evidence of better pupil policy. Both arms used the same 12-answer cap, not the same consumed physics CPU. [Full practice and fit ledger](fit.json)

The assessment, if the matched lesson gate passes, is the first complete ordinary native point from each of eight previously untrained TT507 held starts. Four older paid TT503 starts serve as separately labeled retention controls. Every participant emits a single direct joint increment at 60 Hz from the ordinary public inputs. There is no teaching, movement search, perturbed command, model update, or hidden pose inserted at evaluation. A legal point-winning return still earns credit when the opponent fails to answer. A missing feed is not a near-arm mistake.

The fit stores the teacher's actual desired reference minus the shared cheap target on those positive clocks. We verified that applying the standard actuator clipping and reference update to each such recorded teacher target reproduces what was really sent, independently of the held outcome. In fresh assessment all original comparisons were reused from the independently captured TT507 entrance points, and the four older originals from their exact TT503 tapes. Both nearby learned actors use the original table-specific public phase gate. [Compact exact additions](appended-labels.npz)

The tracked arrays are the two compact append packets. Each 13 MB materialized model also retains the same large frozen entrance bank and need not be stored twice. Run the fit stage to rebuild both exact materializations and verify their hashes without playing another physical point.

~~~bash
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.experimental.tt509_recovery_instruction commissioning
python -m scripts.experimental.tt509_recovery_instruction fit
python -m scripts.experimental.tt509_recovery_exam report
python -m pytest -q tests/test_tt509_recovery_instruction.py
~~~
