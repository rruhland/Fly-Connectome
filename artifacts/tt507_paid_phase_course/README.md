# TT507 · More physically earned experience, same factored arm

The experiment asks whether new physically executed lateral and student-origin coaching experience improves a motor architecture that is already competent. It keeps the inexpensive TT503 temporal readout, public five-clock age, key representation, per-age local affine fit and exact original training bank. The only persistent learner change is appending new paid public target examples to their same age head in chronological blocks. No replay of earlier lesson actions, new planner, feature transform, score tuning, or backpropagation runs at inference.

Practice was prospectively assigned in three blocks of six real points under the same qualified TT478 physical opponent. Each block has four lateral-assigned and two compact-assigned starts. Two points allow full mentor coverage, two let the pupil attempt the first receive, and two start mentored and release later receives to the pupil. Each next phase owner depends only on prior public official own scores and the originally drawn schedule. This keeps real student-controlled turns and their failed starts, and it exposes the trained physical mentor to balls actually created by prior student returns. Practice caps just after the twelfth powered answer; unresolved pending offers at a cap are not losses.

Every recording preserves the exact executed reference and applied command, actual owner on each clock, public input and phase, legal receipt, nonanswers, cap status and eventual native outcome. A phase label is appended only for a genuinely issued mentor choice before the matched receipt's physical contact and followed by an official legal return. Timing signatures are outcome/ownership audits, not model features or timing targets. The auditor reconstructs the actual command from the reference and the recorded physical joint and servo rails. Failed teacher-owned attempts remain in the ledgers. Instructor memory itself is frozen throughout. The student uses the previous actual six-point checkpoint for the next block, so the chronological course can naturally change later receipts.

The fixed independent assessment uses TT462 win-carry streaks. It compares the unmodified original TT503 and the final 18-game bank on all 16 preassigned starts, and the 12-game bank on the first eight already registered. All use the same architecture and no mentor. Six already paid original TT503 streams are a separate, reused retention check, never counted as novel starts. No endpoint is selected by assessment performance. The model never encounters a different physical opponent in this comparison.

## Actual acquisition dose

| Six assigned practice points per block | Own legal returns | Mentored legal and answered | Earned taught receipts following a pupil return | New paid phase clocks | CPU seconds |
|---|---:|---:|---:|---:|---:|
| 1 | 37 | 32 | 5 | 504 | 102.2 |
| 2 | 62 | 47 | 15 | 791 | 159.4 |
| 3 | 42 | 35 | 7 | 573 | 122.6 |

Of the 114 physically mentored paid returns, 47 were actually received left, 38 right, and 29 middle. 1,455 of 1,868 new phase examples came under a lateral-assigned start. The five heads received 429/409/375/340/315 clocks respectively. This expands the 24,089 original active phase examples by 7.75%, with every original row unchanged. Nine games reached the 12-answer acquisition cap, four actual influenced receipts remained unresolved, and the short pupil-led losses were kept. Unassigned and post-receipt coach clocks remain logged but do not become fit labels. The count of mentored paid receipts measures the course, not performance of an autonomous learner.

## Reproduce

Use `PYTHONPATH=.:src`, single-threaded BLAS/OpenMP and `MUJOCO_GL=egl` in the project environment.

```sh
python -m scripts.experimental.tt507_paid_phase_course train --cores 2 4
python -m scripts.experimental.tt507_phase_transfer run --cores 2 4
python -m pytest -q tests/test_tt507_paid_phase_course.py
```

`protocol.json` pins the roster, interpreter behavior and original controller inputs. Each `practice-N.json.gz` keeps the physical actions/referee ledger, and `credit-N.json` gives chronological costs, attained positive and negative windows, and checkpoint hashes. `transfer/protocol.json` freezes actual endpoint checkpoint addresses before any exam.
