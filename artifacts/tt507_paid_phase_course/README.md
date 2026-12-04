# TT507 · More physically earned experience, same factored arm

**The larger course helped the six old paid controls, but it worsened teacher-free play on fresh starts.** On all 16 fresh streaks the expanded TT503 fell from 105 to 69 legal returns, median 5 to 2. The two new zeros both lost an exactly unchanged incoming opening the original paid. Keep the original TT503 for ordinary play.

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

This was not merely more exact duplicates. In the unchanged public key, the new paid examples' median distance to an original example in the same age head was 1.10. The comparable median calibrated across fully excluded original teacher releases was .90. The median of the strongest-axis physically applied change relative to the current student on the same state was .61 normalized, with only two of 1,868 below .025. These are descriptive novelty checks, not held gating signals. [Novelty and actual-command audit](exposure-audit.json)

## Teacher-free assessment

| Preassigned complete streaks | Original returns / median / zero | After 12 games | After 18 games |
|---|---:|---:|---:|
| All 16 fresh | 105 / 5 / 0 | — | 69 / 2 / 2 |
| The same first eight fresh (three-role comparison) | 66 / 5 / 0 | 26 / 1.5 / 2 | 48 / 5.5 / 1 |
| Eight fresh compact | 84 / 9 / 0 | — | 37 / 2.5 / 0 |
| Eight fresh lateral | 21 / 2 / 0 | — | 32 / 1 / 2 |
| Six already-paid controls (reused, separate) | 23 / 3.5 / 0 | — | 45 / 8 / 0 |

Every assigned streak ended at a real arm fault and was kept. The same one pre-play absent feed appeared in both final fresh arms and was re-served, not graded as a miss. All 105 and 69 legal fresh returns were physically answered. The prior controls after training had 44 powered answers plus one genuine won-on-return point. That legal return counted and the streak resumed with its next ordinary service. Initial original TT503 control reproduced exactly before trusting all six archived control baselines.

Five fresh streaks improved, nine worsened and two tied. The final median difference was −3, with a small-sample paired-start bootstrap interval [−6, +3]. No completely identical incoming fault was rescued. Original paid and answered all 16 opening deliveries and final retained 14, losing both lateral openings despite a higher lateral total. Compact regression happened later even though all eight originally paid openings held. The six already-paid control paths all kept opening payment, five improved, and one tied. This is not a generic failure to retain all old play. It is failure to transfer reliably from this course to fresh later and wider receives.

The long lateral gain `13066` went **3→15**, beginning with a changed but already legal first stroke. The later physical arrivals then differed. Exact action-only replay verified all three and fifteen powered replies, with 16,007 clearance samples, minimum 15.71 mm and no penetrations. On the exactly shared opening of `4474`, the original legal/answered opening became an own-half fault and the streak fell **3→0**. Both physically touched, within half a millimeter of the same ball-center position. Forward/upward departure fell from 3.23/2.77 to 2.76/2.62 m/s. Independent playback verified the fault and original three replies with 4,066 clear samples and minimum 15.54 mm. [Paired held gain](transfer/exact-held-witness.json) · [Paired held regression](transfer/exact-held-regression.json)

**Decision** · Do not deploy the expanded bank. Meaningfully different, physically successful practice uncovered a favorable reused subset and some longer fresh rallies, but the same direct architecture did not infer robust performance from it at this dose. An outcome-aware next comparison should distinguish teacher departures that *improve the pupil's same reached receipt* from alternative already-paid teacher departures that lead to a changing future rally. Blindly appending more valid driving labels is not supported by these matched results. No endpoint or threshold was substituted for the preassigned final comparison.

## Reproduce

Use `PYTHONPATH=.:src`, single-threaded BLAS/OpenMP and `MUJOCO_GL=egl` in the project environment.

```sh
python -m scripts.experimental.tt507_paid_phase_course train --cores 2 4
python -m scripts.experimental.tt507_phase_transfer run --cores 2 4
python -m scripts.experimental.tt507_exposure_audit
python -m scripts.experimental.tt507_native_witness --core 4
python -m scripts.experimental.tt507_native_witness --regression --core 2
python -m pytest -q tests/test_tt507_paid_phase_course.py
```

`protocol.json` pins the roster, interpreter behavior and original controller inputs. Each `practice-N.json.gz` keeps the physical actions/referee ledger, and `credit-N.json` gives chronological costs, attained positive and negative windows, and checkpoint hashes. `transfer/protocol.json` freezes actual endpoint checkpoint addresses before any exam.
