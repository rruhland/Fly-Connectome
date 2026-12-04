# TT495 · Can observed stroke geometry identify the better direction?

**The archived action could often be recognized given the blade motion it actually achieved. We could not establish a usable direction before issuing the action.** No chooser was deployed, no new point was simulated, the raw DeepField and TT478 opponent were unchanged, and the separately allocated TT493 held and reserve shots were not opened.

TT493 had real swing authority but its pre-action classifier ranked the wrong signed action on all four otherwise rescuable delayed receipts. TT454 improved prediction of absolute observed flight without reliably predicting signed changes. This study tested whether a much more constrained shared physical relation could close that gap. It estimates a vector impulse from public relative face/ball velocity, with closing-normal and tangential terms tied across output axes and a separate soft rim regime. A generic ridge fit receives the same information. Neither uses a native collision timestamp, ball state, blade pose, spin, target lane or hand-coded landing rule. The change model is trained on differences between genuinely enacted, matched signed actions, not differences between unrelated successful and failed examples. The ordinary data calibrate which observed departures may be useful. The transferable idea was Matsushima et al.'s separately learned paddle-to-ball outcome map, without their landing planner. [Matsushima et al., IEEE Transactions on Robotics (2005)](https://doi.org/10.1109/TRO.2005.844689)

## Evidence and split

- 210 ordinary arrived balls across 57 measured release IDs, including 154 legal returns. The 153 that elicited a powered answer and the one won on an unanswered legal return both get the same legal credit. Retired TT490 exam controls are now explicitly factual calibration, not new held evidence. Of the 56 arm faults, 39 still had a measurable outward velocity and 17 did not. A missing departure is not a measured zero.
- 100 prior physical alternatives at 30 matched cue/phase groups over 20 different release IDs. Each baseline/alternative really used the identical prior commands, observed start and incoming ball. The two clocks on the same TT493 ball are not independent shots. All ordinary receipts, paired alternatives and phases sharing a release ID are left outside that release's fit.
- A shared pre-action basis establishes sideways, forward against the inbound direction, and upward orthogonal to the inbound direction. The proxy relation is taken from the body and optical inward samples the alternative *actually* attained. The prerecorded future observations can be affected by intervention and contact truncation. This is a favorable offline diagnostic, not an online feature or forecast. Native referee/far delivery events verify and delimit factual receipts, not near impact geometry or outcome features. Outbound velocity uses at least two observed frames after a confirmed outward turn. The second camera plane at y = −.65 m is retained separately.

Across 193 ordinary visible departures, release-excluded RMS in sideways, forward, up was **0.292 / 0.369 / 0.379 m/s** for the impulse, versus **0.247 / 0.338 / 0.365** for generic ridge and **0.741 / 0.573 / 1.649** for the released-out ordinary mean. The corresponding legal Brier scores across all 210 ordinary contacts and passes were **.136 / .136 / .198**. That is real conditional outcome information. It does not by itself identify an action effect.

## Signed effects and earned selections

For the primary later TT493 handoff, 28/40 control/alternative rows had measured outward speed. 28 also crossed the farther plane. Of 30 signed comparisons against the same unchanged arm, only **17 across six releases** had measurable speeds on both branches. The others did not receive artificial zero speed labels. All 40 had a geometric proxy. Results in the shared inbound/body frame were as follows.

| Component | Material pairs / releases | Direction majority | Impulse signs | Generic signs | RMS m/s, zero change → impulse / generic |
|---|---:|---:|---:|---:|---:|
| Sideways | 4 / 4 | 4/4 | 4/4 | 4/4 | .262 → .140 / .122 |
| Forward | 3 / 2 | 2/3 | 3/3 | 3/3 | .346 → .154 / .154 |
| Upward | 2 / 1 | 2/2 | 2/2 | 2/2 | .375 → .191 / .243 |

Both required axes missed the predeclared eight contrasts/four releases bar, and upward did not beat the release-excluded signed-option majority. Comparing every available pair of actions only descriptively gives eight material forward differences across four releases and two upward across one; it does not make shared branches independent. Pooling earlier phases gives 19 material forward pairs from ten releases, but the structured model's RMS then loses to zero change, **.580 vs .446 m/s**, while generic is .394. The magnitude result does not carry over earliest phases. The stopped gate in `identification.json` is unchanged.

With attained geometry, the impulse ranker chose **3 of 4** possible new legal, powered delayed returns while losing **0 of 4** previously legal controls. Same-input generic chose **4 of 4**, also losing none. Each achieved-information ranker changes the same ten complete archived totals from **24 to 62 returns**. The largest points matter, but neither is a deployable chooser and the ordinary game distribution was not resampled. At the earlier TT490 cut the impulse picked **0 of 6** possible new near returns, so conditional ranking itself is stage-sensitive. A separately labeled post-hoc control fit **only** on ordinary trajectories, with no signed training branches, chose 4/4 on later attained geometry with either model and retained every paid ball. Signed fitting is not what made that descriptive separation possible. The next missing link is estimating *which attained geometry the proposed direct action would cause* at the genuine public decision time.

## Real continuations kept in the record

| Archived receipt | Actual complete game(s) with that one intervention | What the ranked choices do given attained geometry |
|---|---|---|
| TT493 8845 fourth, delayed | **3 → 20**, first new return answered, 6.35 → 32.50 s. The same signed change earlier earned only **4**. | Both identify the delayed 20-return branch. The alternative delayed sagittal branch also legally answered but ended at 8. TT493 independently reissued the 3 and 20 with exact controls and CAD clearance. |
| TT493 12221 second, delayed | **1 → 12**, new return answered, 3.39 → 20.97 s. | Both choose it. |
| TT493 12013 fourth, delayed | **3 → 7**, new return answered, 7.04 → 13.41 s. | Both choose it. A close alternative also answered but reached 4. |
| TT490 15365 eleventh | Originally paid; the unchanged whole point reached **12**, other paid actions reached **11**, **13**, **29**. The 29-return point lasted 47.47 s, vs 20.62 s raw. | Generic picks 29, impulse picks 11. Paid selection is not continuation optimization. |
| TT493 4269 second, delayed | Originally paid; every alternative still paid and drew an answer. Their whole points were **8**, **16** and **2**, vs **8** raw. | Both keep raw. First-response legality alone cannot distinguish the better 16 and harmful 2. |

The selected sums are descriptions of played branches only. Once the corrected legal return changes a subsequent opponent response, scores beyond it are from the resulting different physical rally. None is evidence that each later receive independently improved, or that scores persist in typical matches.

**Decision** · Leave the holdout closed. Another factual velocity fit or threshold sweep does not address the bottleneck. The useful next lever would be a strictly pre-action prediction of a feasible joint correction's achieved blade state over the actual remaining clocks, paired with a small factual check that independent receipts span measurable upward changes. Preserve absent/full departures as distinct, retain paid controls, and require the predicted winning action to earn real protected continuation before opening a new assessment. TT482's public actuator fit is reusable for that, but was not composed with the hindsight geometry here.

## Reproduce

Run from the repository with `PYTHONPATH=.:src`, NumPy/SciPy and the existing `.venv`.

```sh
python -m scripts.experimental.tt495_contact_corpus
python -m scripts.experimental.tt495_signed_contact
python -m scripts.experimental.tt495_archive_readout
python -m pytest -q tests/test_tt495_signed_contact.py
```

`protocol.json` pins the exact public data and reader, `public-corpus.json.gz` stores the per-encounter observations, and `identification-protocol.json` pins the rule and corpus addresses. `identification.json` gives every released-out prediction and physically enacted outcome. `readout.json` is a post-hoc ordinary-only diagnostic and long-trajectory ledger, not a revised gate.
