# TT321 · Search is usually missing a candidate, not choosing the wrong finalist

Across nine existing ordinary TT273 tapes, 95 complete role-points supplied 706 legal incoming balls and 646 distinct physical arrivals. The arm paid 624. Of 82 actual misses, 60 were untouched and 22 made a native contact without returning legally. All 82 had a real stock search call. Sixty-three never chose a candidate, and seventy-five never accepted a candidate with two nominal robustness votes before the actual offer ended. The ending boundary is retrospective and cannot be used to authorize a live intervention. These figures describe one finite archive with some physically duplicate arrivals across roles. They do not mean all such balls are mechanically reachable or independently observed. [Reproducible role and exact-arrival ledger](wide-evidence.json)

| Last accepted search result before the actual end of an offer | Paid | Touched fault | Untouched |
| --- | ---: | ---: | ---: |
| Two nominal robustness votes | 599 | 3 | 3 |
| Weaker candidate | 24 | 9 | 4 |
| No chosen candidate | 1 | 10 | 53 |

The priority is to construct a feasible action for the uncovered receipts without interrupting routinely good strokes. This is not a causal early `no plan` detector. An ordinary late candidate can still convert a ball when both early searches were weak. Nor does this role-count estimate the chance of 100 exchanges. As a design scale only, equal independent combined-exchange risk would have to fall below about 0.69% for half of points to reach 100. Closing that gap and retaining wide placements requires changing the distribution of ordinary reliability, not reproducing a record on one favorable trajectory.

## A different motion family rather than another archive selector

The original clocked motor library is not the source of the new candidate actions. Learn attempted effects in a frame aligned with the measured incoming ball velocity and projected gravity axis. The joint encoders supply the attained face orientation and surface movement. The public post-contact images supply the change in the ball velocity. Each observation is paired to a scored legal own landing and actual legal reply *through the ordinary scoring clock*. The fit does not get native contact clocks, exact true ball state, opponent choices, outcome-based holdout preparation, or the original donor's joint command trajectory. A running athlete can seek multiple such learned effects rather than a hard-coded return direction or table landing destination.

The prior TT305 whole-release split yields 88 independently observed paid-and-answered interior effects on 13 fitting releases and 40 effects on six held releases. Held mean ball-velocity-change error, equally weighting releases, is .917 m/s using the mean of three context neighbors and 1.388 m/s using the overall learned mean. An evaluator picking the closest of the three hypotheses achieves .623 m/s. That last number is only a support diagnostic. The method does not know which motion would be successful on a different live body merely because a related attained effect was seen. [Effect inputs, pinned split and observational metrics](effect-support.json)

The feedback actor samples times on the approaching ball's flight rather than preassigning stroke depth. It checks two causal optical forecasts, configures a stock-limited face and surface movement with observed body dynamics, and uses attained encoder angles and rates in the response. There is no prescribed outward vector. The response favored in this test is close to one from previous paid and answered contacts in the relative visual frame. The cheap contact law is a consistency prior, not a simulated reward. At the second weak stock search the actor can only make a bounded first preparation shared by two supported responses. Only after a third weak decision can it commit and retarget the effect continuously on actual fresh inputs. A recovered strong stock plan protects the existing controller before commitment. This starts on usable actual vision, not on an asserted earlier cue than TT295. [Fixed policy and disjoint physical assignment](protocol.json)

This is not TT39's open-loop contact inversion, TT295's fixed outgoing-to-mid-table approximation for moving capture, TT65's shared offset search, TT293's direct imitation of costly command windows, or TT313's virtual replay of a new search. The new claim to test is whether measured relative effects plus stock-limited feedback constitute useful *additional* actions on the ordinary physical arm. Robust MPC's distinction between keeping a real feedback policy within an uncertainty tube and scoring an unissued open-loop plan is useful here. This pilot does not prove the nonlinear certificate of such a tube. [TT39 terminal inversion](../tt39-terminal/README.md) · [TT295 capture interval](../tt295_moving_capture/README.md) · [TT65 learned direct correction](../tt65_shared_motor_policy/README.md) · [TT293 command lease](../tt293_search_amortization/README.md) · [TT313 virtual lease](../tt313_one_lease/README.md) · [Mayne, Seron and Raković on feedback tubes](https://doi.org/10.1016/j.automatica.2004.08.019)

## Predeclared falsifier

Four existing TT307 ordinary launches were locked before an altered physical trajectory was played. All four are disjoint from TT318's assignments and the public fit and validation releases. The two stock failures exercise an untouched right-wing input (`7333`) and an outer left touch fault (`8751`). The two stock controls (`9983`, `12055`) had weak early choices but later recovered and paid. Both roles use the identical attained ordinary TT296 checkpoint, measured launch coefficients, unmodified TT273 law and original card seeds. The short native cap permits an actual following legal far answer. It does not measure complete rally performance. A changed or missing first legal ball stays in the comparison and cannot be called a rescue.

Proceed only if both failed balls newly pay and receive legal powered replies at unchanged incoming receipts, with both paid controls preserved. Anything weaker can reveal an authority, modeling or timing failure, but does not merit a long wider course. A later independent ordinary comparison would need fewer native failures per legal ball, improvements across release groups rather than one exceptional point, and an upward survival distribution through 15, 30 and 100 while actual wider spatial coverage stays visible. These are physical outcomes, not an improvement in reconstructing archived commands.

## The policy abstained on all four physical tests

All eight opening receipts matched exactly. Whole short command and native event tapes also match across the two roles. Both modes returned and received an actual legal reply on `9983` and `12055`, and neither returned `7333` or `8751`. **No proposed action was issued.** This does not test whether deliberately issuing one of the rejected movements would rescue a ball.

| Known opening | Stock and feedback result | What the alternative could nominate |
| --- | --- | --- |
| `7333` | No touch | Best first support at tick 66 fit within 11 mm but had 231 ms of modeled travel deficit and 3.10 m/s of echo mismatch. |
| `8751` | A physical touch at x −.417 m and z 1.131 m, followed by failure | At tick 78, a 15 mm pose gap and .77 m/s echo mismatch came with a 420 ms travel deficit. Two later comparatively well-fit options still had deficits of 236 and 285 ms. |
| `9983` | Paid and answered | Two eligible options at tick 82, with best estimated slack +92 ms. They did not agree enough on the first command to prepare. Stock became robust at tick 84. |
| `12055` | Paid and answered | No eligible option before stock recovered at tick 77. That is not evidence the stock paid motion was itself infeasible. |

The modeled time deficits apply to these candidate effects and joint branches only. They are not measured stock-arm limits. The additional policy cost was 38–78 ms p95 across the four arms' active observation clocks, so this implementation also misses a 60 Hz deadline. Do not promote the portfolio or relax its full-pose checks globally. The promising untested distinction is whether an earlier partial action can use physical authority that is insufficient to complete the requested contact pose. [Paired ledger](paired-results.json) · [Unchanged native short controls](stock.json.gz) · [Feedback tape and rejected candidate estimates](feedback.json.gz)

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.experimental.tt321_wide_leverage
python -m scripts.experimental.tt321_relative_feedback report
python -m pytest -q tests/test_tt321_relative_feedback.py
```
