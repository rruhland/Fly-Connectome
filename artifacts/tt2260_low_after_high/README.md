# Rapid high-to-low changes in native rallies

**The physical opponent delivered six large drops on the historical online path, up from one with TT2220. The arm returned two.** Five came from the revised search, which still requires the opponent to reach the ball, strike it with its paddle and send it to a timed reachable region of the arm. The arm's median stayed at two. These are short simulated development runs. Keep the standard TT478 achievements separate.

## What changed on the far side

[TT2220](../tt2220_flat_depth/online/protocol.json) tried to make one ball both deep and much flatter immediately after a high bounce. [TT2260](online/protocol.json) uses the same initial state, twelve historical starts, continuous target draws, 14 contact windows and up to 64 native candidate checks on a depth request after a rise of at least 2.92 m/s. It draws a shorter 0.56–0.88 m bounce reference, adjusts the approach speed and ranks estimated paths by proximity to previously attained postures. A substitution requires a forecast drop of at least 1.01 m/s, verified physical impact, table clearance, legal bounce and timed reach certificate. Otherwise the TT2080 depth search remains available. The request keeps its original family label. We grade depth and rise from the delivery.

On six opportunities in each historical online panel, the first search checked 384 strokes. TT2220 found eight certified candidates and just one that was deep enough, with no large drop. TT2260 found 120 certified candidates including 112 forecast drops of at least 1 m/s. Five requests produced real low alternatives. The sixth, on 9990, used the ordinary depth search and also achieved a large drop. Five lower bounces ranged from 0.49 to 0.94 m in depth. Contact and speed constraints, native integrator, learner inputs and joint limits are unchanged. The rival uses its own flight and contact search. Its state and certificates are unavailable to the player.

## Historical online path

The [audit](../tt2261_low_audit/summary.json) measures consecutive **actual** arrivals within each point, including those that bounce too deep to cross the usual receive line. Change thresholds are 24 cm laterally, 25 cm in bounce depth, 0.90 m/s forward pace, 15° in horizontal approach angle and 1 m/s in upward speed immediately after table separation. Multi-change means at least two at once. Consecutive means that condition holds twice running. Each category counts paid returns over opportunities and categories can overlap.

| Measurement | TT2220 | TT2260 |
|---|---:|---:|
| Physical replies to legal arm shots | 21/21 | 25/25 |
| Earned replies returned by the arm | 10/21 | 14/25 |
| Lateral change | 5/13 | 7/15 |
| Depth change | 6/15 | 8/15 |
| Pace change | 8/14 | 11/17 |
| Angle change | 4/7 | 4/8 |
| Rise change | 0/1 | 2/6 |
| Multi-change | 7/16 | 10/19 |
| Consecutive multi-change | 0/5 | 2/7 |
| Deep bounce ≥1.10 m | 1/9 | 2/7 |
| No threshold crossed | 0/0 | 0/0 |

TT2260 returned all three contacts at least 1.25 m high, four of ten projected wide shots and two of five substitutions. All four large-drop failures were estimated rim hits. No ordinary target fallback was logged among the 25 earned deliveries. The single substitution fallback is counted separately. The 10th, 50th and 90th percentiles of time between opponent impacts were 1.62, 1.71 and 1.82 seconds. Bounce-to-touch time ranged from 0.12 to 0.28 seconds at those outer percentiles. This shows abrupt changes but cannot establish full workspace coverage or a sustained 99% response rate.

## What learning changed

Each historical condition played all twelve starts until an actual arm fault. Public camera and body observations drive the motor directly. TT994 handles openings. Online chooses between ordinary TT994 and the TT2051 rise using 71 earlier paired outcomes plus observed rewards for chosen movements. Frozen suppresses selector updates only. The two other controls use one action on all earned arrivals. Ordinary updates continue when that motor is used. [TT2262–63](../tt2262_low_controls/summary.json) verified 14,227 commands in total. The controller receives no credit for serving or for a partner loss. Streaks survive opponent misses.

| Selector | Median | Total | Zeros | Large drops | Deep | Consecutive multi-change |
|---|---:|---:|---:|---:|---:|---:|
| Online | 2 | 25 | 1 | 2/6 | 2/7 | 2/7 |
| Frozen | 2 | 25 | 1 | 2/6 | 2/7 | 2/7 |
| Ordinary | 1.5 | 22 | 1 | 3/5 | 1/6 | 3/8 |
| Always rise | 1 | 14 | 1 | 0/2 | 0/3 | 0/2 |

The online arm had two net first matched saves against ordinary. It changed just one choice compared to frozen on 12592, and both failed. The shots downstream of a different stroke can differ. There was no evidence here that updates beat the paired prior.

## Earlier strokes and new low-shot practice

[TT2264](../tt2264_response_bank/effects.json) reissued all 25 incoming histories from onset with identical original outcomes. The 61 earlier options could rescue six of eleven failures with hindsight. Five timing variants of the TT2051 stroke rescued two. Among four failed large drops these counts fell to two and one. Neither met the threshold of three. An estimated rim miss is insufficient evidence that an earlier winning program exists.

[TT2270](../tt2270_low_transfer/protocol.json) tested whether one shared correction would improve the rising action across low approaches. The onset projection of 1.04 m or lower was chosen after examining TT2260 failures. There were 99 such cases among the first 204 archived approaches, 59 among the separate later 142 and 14 on the TT2260 path. Each round compared the current movement and eight pairs of opposing changes on all 99 training flights. The shared rule maximized the number of legal returns and broke ties by the mean capped cost of failures. Five rounds per condition. The learner can apply a fixed vector to the learned movement without planning. Grading used native teacher trials.

| Direct motion | Earlier 99 | Later 59 | TT2260 low 14 |
|---|---:|---:|---:|
| Recorded commands | 34 | 17 | 3 |
| Starting program 40 | 25 | 14 | 0 |
| Prior TT2051 | 46 | 25 | 2 |
| Shared change with graded misses | 49 | 19 | 4 |
| Same with award count only | 54 | 26 | 2 |
| Shared change restarting from 40 | 43 | 19 | 1 |
| Local TT2051 updates | 56 | 20 | 1 |

[TT2271](../tt2270_low_transfer/summary.json) reconstructed the fits and previous scores. The shared rule saved three but displaced nine earlier wins on the later set. Award count alone gained one net. The two additional TT2260 wins came on 12424 and 7267, neither a large drop. Do not promote these adjustments. All comparisons here are isolated opportunities, with no simulated continuation credit.

## How much room is there for selection alone?

[TT2272](../tt2272_low_sensitivity/summary.json) examined the actual command tape plus each nominally successful earlier option on 24 of 25 TT2260 arrivals. The onset of 14180 leg 2 followed the table bounce by one control, so it cannot test a pre-bounce perturbation and was excluded. Reissue the same commands with ±1 mm vertical displacements at onset. Separately apply the same displacements after table separation on ascent at or above 0.84 m. Survival requires a nominal legal return and a legal return for both signs with the same movement. The shifts are diagnostic. No shifted returns count in a streak.

| Group | Nominal coverage | Both onset shifts | Both post-bounce shifts |
|---|---:|---:|---:|
| Any option including actual commands | 19/24 | 12/24 | 17/24 |
| Actual commands only | 13/24 | 8/24 | 13/24 |
| Any option on low projections | 8/13 | 3/13 | 6/13 |
| Any option on large drops | 3/5 | 1/5 | 2/5 |

These are upper bounds for this bank on these particular observations. The same displacement before the bounce was more consequential than afterwards. More accurate selection alone would leave most low shots without a demonstrated robust movement. See the [earlier table timing study](../tt2210_wide_access/README.md).

## Reproduction

Use the existing virtual environment with PYTHONPATH=.:src, EGL and one math thread. From clean experiment folders, invoke python -m scripts.experimental followed by a dot and the module below. Run physical reissues in their own processes to start with the stock drive.

1. tt2260_low_after_high design, play 0 and witness as separate invocations. Run tt2261_low_audit.
2. tt2262_low_controls design. For the three controls use the snippet below. The original combined entry point attempted to initialize the native driver twice. All saved games completed before that verifier startup failure. TT2263 replayed them independently.
3. tt2264_response_bank capture 0 then run 0. Run tt2270_low_transfer design then run once per role carry, wins, restart and local. Run tt2271_low_scores and tt2272_low_sensitivity 0.
4. See [new starts and live controls](../tt2280_fresh_switch/README.md) for the prospective comparison.

```bash
for role in frozen prior direct
do
    python -c 'import sys
sys.setrecursionlimit(5000)
from scripts.experimental import tt2263_control_audit as audit
with audit.J.study(audit.ROOT):
    audit.J.F.play(sys.argv[1], "0")' "$role"
    python -m scripts.experimental.tt2263_control_audit witness "$role"
done
python -m scripts.experimental.tt2263_control_audit review
```
