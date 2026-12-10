# TT558 — broader physical lessons on reached ordinary TT503 states

TT558 commissions corrections that demonstrably beat the stock arm on the **same actual incoming ball**. The mentor, TT503 and opponent are unchanged from TT553. The old 16 release-held receipt trials are reused only as a comparison and never enter the broader learner's fit. No TT556 or TT557 enrolled test, retention, or continuation release entered practice.

## What the arm actually experienced

The frozen archival ordinary-stock frame contains 621 real received balls from 113 release-distinct first physical points. There are 510 later receipts, including 94 actual faults. The first ball is excluded by design, and 110 later receipts are outside the fixed acquisition time/leg bound, so their inclusion probability is zero. The 400 acquirable later receipts are a bounded frame, not a representative summary of all possible TT478 balls.

The 36 practice releases are balanced across compact and lateral, with separate actual near-bounce depth tags. A uniform probability sample of eight paid releases per width followed by one uniform paid receipt per release supplies 16 ordinary paid invitations. Four further paid near-rim controls and 16 faults enrich the evidence. The available fault frame produced two actual untouched lateral invites rather than four. No eligible untouched compact fault remained after the probability-paid draw. The two reserved compact slots were filled by the prescribed touched-fault fallback. Exact per-case conditional sampling probabilities and original fault/missingness counts stay in the [frozen enrollment](protocol.json) and [full ordinary receipt frame](ordinary-receive-frame.json.gz).

The half-mixed pupil/mentor now runs first. A second full-mentor physical stroke is tried only if the first option or unchanged stock has not reached the available credit ceiling, with one fixed paid control audit per width. The current shot must legally land. If it does, the unchanged ordinary TT503 controller immediately owns the next true receive. If an equal legal intervention earns a real powered reply and next legal own ball this is stronger than failing that next actual ball. Own winner credit never requires a hypothetical opponent response. Teaching never uses a predicted hit, a nominal rollout reward, or unissued teacher motion.

| Actually compared current faults | Later physical faults | Newly legal with half or full mentor |
| --- | ---: | ---: |
| Compact, deeper | 4 | 4 |
| Compact, shorter | 4 | 4 |
| Lateral, deeper | 4 | 3 |
| Lateral, shorter | 4 | 3 |
| All | 16 | 14 |

The 36 cuts produced 21 positive teaching choices, including on originally paid balls whose real next reply improved. All ordinary-paid controls were scheduled whether help looked promising or not. The collection executed 36 half branches and 10 full branches, avoiding 26 second trials under the presealed logic. The branches consumed 281.7 CPU seconds plus the independent engineering witness. An actual complete half-assisted point matched bit-for-bit between standard and TT546's qualified 30 Hz ROI renderer for issued controls, public coaching packets, cut, events and placements. That fixture's measured execution was 10.66→7.84 CPU seconds. The broader course does not use odd images. [Collection rules](collection-protocol.json) · [Actual relative outcomes](actual-credit.json) · [ROI proof](roi-parity.json)

TT557's engineers revised a pre-course prototype after our reservation. Its exact previously pinned manifest is preserved. We verified unchanged releases, actual shots, reserves, continuation draws, and old retention assignments, with no physical or release ID overlap. No TT558 source tape, protocol, assignment or played branch changed. [Reservation provenance](reservation-provenance.json)

## Direct assimilation

The single frozen decoder uses TT553's camera/body features, context and current-motion radii, two-corroborating-releases rule and zero fallback. It fits from physically issued improvement, with zero anchors for priced ties and worse choices. It uses the archived eligible width-by-paid/fault prevalences to reweight the enriched practice and keeps the independently sampled paid anchors dominant within that stratum. The signed feedback for each new tick comes from current observed state. No phase state from sensors is synthesized from native contact, no score/event rearming, teacher, path queue, optimization, native body/ball coordinate or scenario ID runs in the trained direct controller. Original requests and actual stock decision clocks remain unchanged.

The reproduced-receive harness restores stock after the current paid return so the continuation comparison measures the changed exit, not another application of the new arm. This switch is an evaluator intervention only and is absent from the direct controller. [Frozen direct protocol](direct-protocol.json) · [Frozen learned buffer](direct-bank.json.gz)

## Exact held comparison and the failure mechanism

All 16 historically assigned TT553 comparison cuts reproduced the exact original signed and physical prefix. Seven were known actual mentor-rescuable misses. The old release-held direct TT553 pupil changed two of these into powered legal returns, with two further improved paid continuations and one worsened paid continuation. **The broader fitted pupil issued no material change at any of the 16 cuts and retained the original outcomes.** No new whole-game roster was opened. This is not a failed physical execution of a new movement. There was no new movement with sufficient authority to test.

The original metric is too broad for the weighted rule to distinguish these states. All 21 positive practice anchors were within its support radius of **every** held receipt, including both eligible and ineligible paid controls. Nearest weighted metric distances ranged .082–.435, inside the .92 configured radius. Each physical cut had positive vote mass 5.80–7.44 and zero-anchor mass 17.71–24.45. Calibrating to natural paid prevalence under the original “positive exceeds zero plus 1.05” rule effectively gives the whole population one decision. A tested tie is not a harm, and one should not infer real signed value of the deployed interpolation from the outcome of a different mentor-owned action. Another threshold sweep on these cases would not test that. The appropriate next evidence is to physically issue a cross-source learned movement on training states and fit its own signed legal/next-return changes, including actual harms and ties separately. [Matched physical tests](matched-results.json) · [Cue and physical breakdown](summary.json)

Depth matters descriptively and not yet causally. The archived later stock frame earned 91/123 deep receipts and 325/387 shorter receipts. The early eligible optical cut preceded actual bounce by 56 ms at deep assignments and 6 ms at short ones (median). The original touched deep samples had 225 ms from actual bounce to contact, versus 272 ms short. This makes lost postbounce control time plausible, but the original public opportunity was available **earlier** on deep cases and teachers enacted successful moves at both depths. Actual lateral teacher/half saves were 3/4 deep and 3/4 shorter. The direct pupil did not resolve the one deep or two shorter mentor-rescuable lateral holds because it abstained on all three. The more informative next comparison is real learned motion with equal pre-strike prefixes, not a shallower definition of a hard ball.

The 30 Hz ROI change was checked per enrollment. It passed the independent entire branch witness, and 45 of 46 accepted branches used it. Lateral practice release 5339's ROI trial did not exactly reproduce stock at tick 152. The discrepancy is kept in that receipt and the identical assignment was executed with full rendering, which restored exact original prefix parity. Its saved real paid intervention uses that original camera. [5339 full-render replay](11-5339-half.json.gz)

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt558_reservation_receipt check
python -m scripts.experimental.tt558_reservation_receipt resume --core 1
python -m scripts.experimental.tt558_broader_direct fit
python -m scripts.experimental.tt558_broader_direct held --core 1
python -m scripts.experimental.tt558_broader_audit
python -m pytest -q tests/test_tt558_broader_practice.py tests/test_tt553_relative_practice.py
```
