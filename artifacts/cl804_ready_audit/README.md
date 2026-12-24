# CL804 · Four Ready losses persisted because the final targets stayed displaced

[Protocol](PROTOCOL.md) · [Audit](../../scripts/continual/ready_audit.py) · [Results](results.json) · [Tests](../../tests/test_ready_audit.py)

**Simply watching the same held commands longer would leave all four losses in place.** On each [CL803](../cl803_ready_replication/README.md) loss both balls had ended, both controllers had stopped issuing changes, and the online arm had at least 833 ms of subsequent observations. Each online arm settled outside its prepared Ready tolerance. One different online target, 80307, was close enough for additional settling to help. The remaining unresolved trials need a longer test.

## Matched histories

Use all 24 later drops per arm and panel. Each cell shows reset → online, with each arm graded against its own prepared pose. Near Ready requires all five joints within .35° on every one of the last five saved readings. The last reading precedes the step starting at index 59, at 1.967 s. The simulation covers two seconds. The ball can end before permission expires. Exact exit time is unavailable.

| Subset and score | CL803 | [CL802](../cl802_learned_ready/README.md) |
|---|---:|---:|
| All, final score | 5 → 1 of 24 | 4 → 7 of 24 |
| Both balls ended | 5 → 1 of 16 | 4 → 7 of 13 |
| Both permissions expired | 5 → 1 of 15 | 3 → 6 of 12 |
| Both expired, limiting held targets | 5 → 2 of 15 | 3 → 6 of 12 |
| Both observed for ≥200 ms after expiry, final | 4 → 1 of 11 | 3 → 6 of 12 |
| Same subset at exactly +200 ms | 3 → 1 of 11 | 1 → 1 of 12 |
| All, final using 1.5° instead | 8 → 9 of 24 | 8 → 11 of 24 |

Neither panel changed its Ready score on pairs with an open ball. CL803 had five such pairs with one open ball and three with both open. Seven online and five reset offers retained permission. One online edge exit was among them. Their eventual recovery is unknown. Online 80307 had just five intervals after expiry, ending .424° away while holding a .088° offset. In this simulator the [normalized pitch response](../../scripts/continual/lag_probe.cjs) reaches the fixed target, the other axes converge and the [settling disturbance](../../scripts/continual/repeat_settling.cjs) decays. The held-target score only applies if commands remain fixed.

CL803 had four losses and no gains. Reset and online each saw four settled balls, on disjoint releases. Two losses changed from settled to edge, one from edge to settled, one stayed edge. CL802 gained five and lost two, four gains changing from edge to settled. Its reset count includes the missed activation 80117. Freezing after the first usable flight ended near Ready in one CL803 and six CL802 cases. The arms' earlier responses affect duration and cause of ending. Conditioning on these outcomes describes the traces and cannot isolate an effect of camera learning.

## What stopped the recovery

While authorized, [the pitch controller](../../scripts/continual/joint_moments.cjs) requests 75% of each previous local pitch target when no future strike is requested after activation of its strike logic. The audit reproduced all 325 such trailing exchanges across the three arms and both panels, including rounding and rate limits. At [optical expiry](../../scripts/continual/exposure_motor.cjs) it retains the last receipt. Every displaced win had fewer opportunities for this return.

| CL803 loss | Last collision, s | Trailing return exchanges | Online held error ° | Online path after expiry ° | Reduction in worst joint error ° |
|---|---:|---:|---:|---:|---:|
| 80317 | .887 → .623 | 11 → 6 | .439 | 1.995 | +.850 |
| 80318 | 1.578 → .545 | 15 → 0 | 2.021 | 2.955 | +.039 |
| 80321 | 1.017 → .482 | 11 → 0 | 2.637 | 1.870 | −.705 |
| 80325 | .933 → .910 | 9 → 3 | .879 | 1.890 | +1.573 |

The final four intervals on these losses had less than .01° total travel. An earlier end can leave a larger error even when there is ample time to settle. On CL803 overall, median worst final five-read error actually fell from 2.22° to 1.85°. A four-count offset alone is .352° and fails the strict criterion. The score is sensitive to tolerance.

| Motion on expired offers, reset → online | CL803 | CL802 |
|---|---:|---:|
| Offers | 19 → 17 | 18 → 16 |
| Median arm path before expiry, ° | 11.33 → 12.75 | 9.97 → 12.62 |
| Total travel on unchanged commands before expiry, ° | 1.01 → .15 | 0 → .75 |
| Median arm path after expiry, ° | 1.65 → 1.67 | 1.86 → 1.50 |
| Reduced worst joint error after expiry | 9 → 10 | 10 → 11 |
| Any reversal after expiry | 10 → 7 | 11 → 8 |
| Outside Ready with <.01° travel on final four intervals | 14 → 10 | 15 → 8 |

Path sums Euclidean joint changes from activation to expiry and from expiry to the last read. A hold before expiry means all five targets match the preceding issued targets. Count movement to the next read. Reversals compare signs within each axis after excluding intervals at or below 3°/s. Measured angles are the archived simulated plant outputs before encoder rounding.

## A separate return test

At two counts per axis per exchange the CL803 online expired offers need a median eight writes and at most 17 to reissue the exact local reference. Returning to the original absolute pose takes median 11 and at most 16. As an exploratory budget, allow another 12 intervals for the nine-knot pitch response and possible 367 ms disturbance triggered at the first hold, then four more for five consecutive readings. With 30 intervals, 12/17 fit that local budget and 15/17 the absolute one. This arithmetic ignores safety checks, visual reacquisition and actual response. Even the seven CL802 online local successes were all outside the original absolute Ready box.

Test return separately after confirmed empty space. Retain the full moving arm, receipt, actuator history, disturbance, tool and learner. Compare hold, bounded return to the prepared pose and return to the original pose on identical terminal histories. Allow one second and record time to five stable reads, renewed motion, visual reacquisition, refusal to restart and the next offered release. Follow open balls to termination. Never treat lost vision alone as clearance. No new actions, continuous restart or physical result here.

## Replay

Run at repository root with Python 3.12 and the pinned Git commit in the protocol. The audit verifies 24 compressed archive hashes, identical first traces, held descents and the original Ready and post-expiry scores. Final generation took .7693 Python CPU seconds and .7810 s elapsed, excluding tests.

```sh
python -m scripts.continual.ready_audit
python -m pytest -q tests/test_ready_audit.py
```
