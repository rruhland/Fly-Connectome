# TT234 Can an early reserve preserve both ordinary and reverse-face strokes?

The original arm has substantial room for a compromise **in issued joint references**. The smallest shift that made the recorded TT228 reverse-face reference joinable kept 169/171 known paid held paths reference-joinable. The real TT228 moving handoff kept only 101/171. The gap between a minimally sufficient reference and the actually attained moving body is the next thing to test. A model of that gap did not improve held prediction of actual payoff, so TT234 ran no plant intervention.

## Exact reference bounds

The archives contain ordinary RGB and encoder rows sampled on causal inward crossings of about y = .65 and −.9 m. A target at the later gate bounds the earlier reference to a box under the stock ±.8 normalized command and 0.086667 rad full-scale stride. Each coordinate can move at most 0.069333 rad per 60 Hz control. This is the exact allowed reference interval, not a plant or contact guarantee. No player is given the future target or gate time.

Stock can join all 274 paid training and 171 paid held references in this arithmetic. For the actual TT228 21.13 mm reverse-face boundary return, stock is short .708 rad on elbow, .512 on yaw, and .387 on wrist roll. Even granting the demonstrated earliest usable forecast on that tape, tick 50, a stock reference cannot join the recorded motion at 3, 6, or 12 ticks before the contact-containing interval. Those reference commitments need to begin by ticks 46, 42, or 38 respectively, ignoring load and tracking lag.

The strict all-route intersection is empty even with 24 preparation ticks. Its binding yaw bounds are +.370 rad for the most restrictive ordinary training path and +.493 rad for the reverse path. Two ordinary held paths independently cannot share any exact reference with that reverse box. These are particular paying alternatives on the same arm, not a claim no other trajectory can return those balls. Granting two extra post-cue controls to the reverse path restores the full training intersection. The full held intersection needs three, or 50 ms. This says nothing about loaded plant feasibility.

## Pareto cost on real paid routes

Move the reference along the shortest straight line from stock into the teacher's exact late-reference box. No payoff scores were used to tune this diagnostic and no new action was executed. The training and held routes are disjoint by release recording.

| Share of move | Minimum prep controls | Remaining reverse gap, rad | Paid training paths retained | Paid held paths retained |
| --- | ---: | ---: | ---: | ---: |
| 0% | 0 | .708 | 274/274 | 171/171 |
| 25% | 3 | .531 | 274/274 | 171/171 |
| 50% | 6 | .354 | 274/274 | 171/171 |
| 75% | 8 | .177 | 274/274 | 170/171 |
| 100% | 11 | 0 | 273/274 | 169/171 |

The closest full reference is [+.493, −1.745, −.982, +1.587, −1.107] rad. It is exactly on the reference box boundary with no spare margin. Both excluded held paths are on the positive-ball-x wing. Because they are the only two individually irreconcilable paths, 169/171 reaches the reference-only ceiling. The actual TT228 moving handoff instead requests [+1.161, −1.396, −.366, +1.658, −1.781] rad, with actual yaw +.947 and elbow −.887 at that clock. It keeps just 44/49, 49/66, and 8/56 held references on the negative-x, middle, and positive-x lanes.

The small inevitable cost of retaining this exact reverse target is distinct from the much larger cost of transplanting its entire actual preparation. It is not yet known whether the modest reserve can physically swing the proper blade pose and speed. The nominal minimum-acceleration proxy even requires 1.47 times its calibrated axis threshold for the actually achieved and paid TT228 trajectory. It must not veto a physical attempt.

## Held real-pay gate

The capacity prediction uses 12 nearest independently rewarded routes, one per other release, and current camera track, joints, reference lag, and as-of-gate encoder secants when available. It combines a reference envelope and a signed position/velocity acceleration proxy calibrated only on the training corpus. The same forecast using settled stock is a control. Targets from the held receive do not enter its prediction. Of 203 held offers, 193 had the required early public cue, including 22 misses. No missing observation was relabeled. TT228 is excluded from scoring-model fitting.

| Inputs | Held Brier, lower is better | Held miss average precision |
| --- | ---: | ---: |
| Optical history | .06873 | .6749 |
| Same RGB and encoder state | .06498 | .7182 |
| Plus margin recomputed from static stock | .06362 | .7057 |
| Plus margin using actual moving state | .06853 | .6541 |

The preassigned real-pay gate failed. The encoder secants and empirical acceleration model are not an adequate plant surrogate. Unlike TT56 and TT94, TT234 tests absolute movement authority for an extreme real branch, not expected distance to a ready pose. TT121 already found that stock starts moving before two public inbound estimates agree. TT172 separately found that adding a learned correction moved the real arm away from its own fitted target.

A physical follow-up should start from the modest reserve, allow the loaded body to settle or measure its velocity, and show an actual low continuation alongside left and right routine controls. Require a real legal landing and powered reply. Do not transplant the full TT228 wind-up as a universal action or use the retrospective proxy as a veto.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.experimental.tt234_attainable_preparation run
python -m pytest -q tests/test_tt234_attainable_preparation.py
```
