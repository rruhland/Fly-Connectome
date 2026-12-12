# TT890 · Can a learned paddle correction transfer across wings?

The contact-frame correction improved left-wing rehearsal from **20 to 24 legal returns** and reduced right-wing rehearsal from **21 to 18**. The right-wing baseline reproduced every archived award. The comparison failed the transfer gate. [Pinned protocol](protocol.json) · [Per-arrival grades and training ledger](summary.json) · [Source](../../scripts/experimental/tt890_contact_frame.py)

| Held historical panel | Archived legal | Incumbent rehearsal | Joint residual | Contact-frame effect | Reversed effect | Incumbent agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TT878 left, 28 arrivals | 19 | 20 | 17 | 24 | 19 | 23/28 |
| TT874 right, 29 arrivals | 21 | 21 | 21 | 18 | 17 | 29/29 |
| All 57 | 40 | 41 | 38 | 42 | 36 | 52/57 |

Among arrivals that the rehearsal baseline classified correctly, the contact-frame effect rescued five real left faults and one real right fault in rehearsal. It also spoiled one previously legal left shot and four right shots, including two from one point. Both paid openings remained legal. The left baseline missed the 85% agreement threshold despite 88.7% pooled balanced accuracy. The right result shows that this particular left-trained correction also harmed right shots where incumbent labels were reproduced exactly. [Per-arrival grades](summary.json)

The training pool used the left-side TT820 and TT875 interventions on the same received ball as the original arm. From each pair, the code estimated the change in two signed tangential offsets, normal closing speed and paddle pitch. The measurement used camera-projected travel to depth −1.50 m and interpolated the two surrounding public encoder samples while both camera tracks still indicated incoming motion. Four paid repairs and three already-legal zero anchors survived the measurement rule, short of the six-rescue gate. Eight pairs lacked the common incoming window, two lacked a projected phase in range and two eligible-phase pairs failed under both controllers. [TT820](../tt820_mixed_coach/README.md) · [TT875](../tt875_wide_faults/README.md) · [Training ledger](summary.json)

The residual uses current stereo and encoder history, with a fixed learned actuator response and a bounded conversion from paddle effects to destination joint commands. The joint comparison learns from the same pairs and optical context in joint-drive coordinates. All four arms share the original recorded control tape as the offline anchor. The experiment uses a fixed public crossing proxy and the TT395 paddle calibration, which can mismeasure the effect when the two branches approach contact at different times. The archived encoder samples used to reconstruct the incumbent tape belong only to the offline rehearsal. The pilot produced no live actions or qualification scores. [TT395 calibration](../tt395_relative_policy/body-map.npz) · [TT656 evaluator](../../scripts/experimental/tt656_feedback_rollout.py)

TT846 and TT874 transferred reflected views and motor commands. TT796 transferred paired joint residuals. TT697 conditioned on a predicted strike to learn the rewards of nominal motor perturbations. TT890 instead estimated the realized relative paddle effects of actual matched left interventions and allocated those effects through the receiving side's own actuator response. Grading the 57 archived arrivals used 3.69 process CPU seconds, including nominal environment setup and excluding compilation. [TT846](../tt846_wing_symmetry/README.md) · [TT874](../tt874_right_transfer/README.md) · [TT796](../tt796_lesson_crossover/README.md) · [TT697](../tt697_anticipated_contact/README.md)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONPATH=.:src
.venv/bin/python -m scripts.experimental.tt890_contact_frame run
.venv/bin/python -m pytest -q tests/test_tt890_contact_frame.py
```
