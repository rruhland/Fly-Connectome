# Full departure forecasts do not earn a new live test

Even when the private partner simulator starts from the **actual** departure position, velocity and spin, its lower-tail rankings barely improve the incumbent. On 17 held TT55 paired strokes, the worst-quartile receiver metric would have changed six choices for a net gain of one physically paid next return over 102 common reply draws. The release-bootstrap interval spans a small loss and gain. Mean height and direct central-low risk did not change any choices. This is a reason to stop before commissioning a new full-state optical export, not a direct test or a mathematical upper bound on predicted inputs. [Sealed method](protocol.json) · [Complete comparison](favorable-departures.json)

## What ran

TT82's archived neutral-carriage simulator already used the complete achieved departure, including spin, and independently seeded physical opponent goals. TT89's cheaper pre-contact distillation did not improve the established ranker. TT133 established that several relative outgoing effects can be predicted on the same optical prefix but did not pass full departure information to the partner. TT113 showed that a much earlier whole-action family can sometimes create genuinely different replies, but also that such alternatives can make results worse and are difficult to qualify on a new public incoming state. This test asks whether the tested *partner and receiver combination* has enough marginal value on the existing attainable repertoire to justify passing a less accurate optical departure to it. It does not assume the previous five-feature height proxy bounds a full native model. [TT82](../tt82_partner_model/README.md) · [TT89](../tt89_partner_distillation/README.md) · [TT133](../tt133_departure_calibration/README.md) · [TT113](../tt113_outgoing_families/README.md)

The two actual strokes on each fork were already legal. Ten independent TT82 private opponent draws were common to both arms. Six different TT55 live physical goals were also common to both arms, disjoint from all synthetic seeds, and the usual RGB/encoder receiver attempted the actual next stroke. The comparator minimizes the original TT133 nominal tactical cost on the same public models and tapes. A rerank is allowed only when both tapes retain virtual legality in all three original camera hypotheses and the tactical cost gap is within .88. The ranked outcomes are projected next height, expected returnability from TT82's frozen own-receiver estimate, the fraction with no measurable next arrival or central height below 1.00 m, and mean estimated returnability over the worst three of ten draws. The frozen receiver uses projected height, transverse position, and forward and vertical speeds. It does not condition on the joint configuration left by each alternative. No estimate or threshold was fitted to these held next returns. [Source hashes, margins and advancement rule](protocol.json)

| Protected metric, 17 held releases | Switches | Real next legal change | Release bootstrap 95% |
| --- | ---: | ---: | ---: |
| Mean projected height | 0 | 0.00 pp | 0.00 to 0.00 pp |
| Mean learned receiver score | 1 | +0.98 pp | 0.00 to +2.94 pp |
| No arrival or central-low probability | 0 | 0.00 pp | 0.00 to 0.00 pp |
| Lower-tail learned receiver score | 6 | +0.98 pp | −1.96 to +3.92 pp |

Thirteen held forks passed the original protection. In the lower-tail comparison, two switches gained one real return each and one lost one. The other three scored the same. The same six switches improved the `h ≥ 1.047 m` rate by 6.86 points but did not make the next ball materially more returnable. An outcome-informed selection on the same protected alternatives could add at most four of 102 held returns, or +3.92 points, on these particular six draws per release. That is hindsight, not repeatable policy performance. The development lower-tail improvement was also small, +1.04 points with a −1.56 to +4.17 point interval. Dropping the protection did not make the held improvement exceed +1.96 points for any metric. [Per-release real scores and alternatives](favorable-departures.json)

No method passed the sealed +3 point held utility gate. No new simulator rollouts or full games were launched. The 0.50 CPU-second offline analysis reuses 980 cached synthetic branch rolls and 588 actual branch replies. A future implementation comparing two candidates over ten synthetic goals under three optical hypotheses would pay as many as 60 full partner rolls per decision for robustness, before the actor could issue a new control. This project has not timed or qualified that live cost.

## Better use of a small physical budget

Measure **which post-strike body states preserve reaching authority for the same next ball**. The late TT186 reverse solve could reproduce a real stroke on calibration, but on its difficult native offer three joints neared their signed rate caps and all six new trials still struck at 67.6–72.5 mm radii. TT41's single lateral-neutral stance reached several low balls but never created a legal impulse. This argues for screening a small *set* of actually attainable braking and handoff trajectories, not another fixed pose, another mean-height score, or simply more late retargeting.

A small paired test would leave the paid outgoing tape unchanged through blade separation, then vary only the safe recovery path from the attained encoders and issued references. Use the same actual powered next ball in both versions under an unchanged far request. Select or reject recovery candidates by available joint travel, direction of velocity and attainable interior face contact over several independent practice rebounds rather than by an estimated opponent goal. Hand back to the normal optical late receiver. Start with two low and two routine independently selected arrivals. Require actual low paid conversions, unchanged incoming events and no routine loss before giving a new actor any games. This is a proposed experiment, not part of the completed diagnostic. [Observed saturation](../tt186_inverse_teacher/README.md) · [Single-stance limitation](../tt41/deadline.md)

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.experimental.tt190_full_departure_risk seal
python -m scripts.experimental.tt190_full_departure_risk screen
python -m pytest -q tests/test_tt190_full_departure_risk.py
```
