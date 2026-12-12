# TT1940–42 · A learned joint adjustment in rapid games

**The simplest adjustment saved two matched shots and displaced none.** It raised the median from two to three on twelve fresh starts. One legal edge bounce got past the partner, leaving its reply rate below the planned 99%. Neither variant passed every requirement. Keep the prior for now.

| 12 complete starts per role | TT994 prior | Mean teacher stroke | Highest practice reward |
|---|---:|---:|---:|
| Median | 2 | 2 | 3 |
| Legal arm returns | 26 | 22 | 34 |
| Longest | 5 | 3 | 6 |
| Immediate failures | 1 | 1 | 1 |
| Physical replies | 26/26 | 22/22 | 33/34 |
| Arm follow-ups won | 15/26 | 11/22 | 22/33 |
| Multiple changes returned | 8/16 | 6/15 | 16/26 |
| Consecutive multiple changes returned | 3/6 | 2/5 | 9/13 |
| Spin changes returned | 11/19 | 7/13 | 16/22 |
| First matched saves / losses | — | 1 / 1 | 2 / 0 |
| Native commands verified | 4,062 | 3,621 | 4,765 |

[Enrollment](reward/protocol.json) used the same new roster, TT1366 reactive opponent, public camera and body observations and independent TT994 memory across arm failures. The first legal arm shot in a point enables the adjustment. At onset, estimate the incoming height and time. In the [TT1880 region](../tt1880_joint_impulse/README.md), add the signed joint changes starting six controls later while retaining the normal servo and camera updates. The mean comes from 14 teachers on earlier own-half failures. Movement 27 had the most legal trials among 37 movements on the first 54 practice cases. Both corrections remain fixed during play. This comparison cannot attribute an advantage to online learning.

## What changed

[TT1941](../tt1941_impact_audit/summary.json) checked first different actions after identical public histories. All 11 differences per variant matched the proposed joint change at +6. Movement 27 saved 8174 and 7276, both estimated rim contacts. The mean also saved 8174 but lost 4470. Large changes later in the streak depend on the opponent. For example, 4470 went from two to six with movement 27 despite both players returning the first changed shot. Causal attribution stops there.

On [15314](reward/fixed-01.json.gz) the fourth arm return clipped the table edge at x ≈ −0.78 m and depth 0.36 m on the opponent's side. At separation the ball was already below playing height. The defensive search reported zero windows. The native referee awarded the return. The replacement serve started at four, paid zero, and the next legal return took the count to five. Keep that missed reply in the denominator.

Diversity uses actual bounces and the [TT1544 definitions](../tt1544_bounce_pressure/README.md). Of 33 follow-ups for movement 27, 12 changed lateral position, 21 depth, 19 pace, 17 angle and one rise by the respective thresholds. Two were brush fallbacks. Only one had no changes above threshold. No role received a follow-up as deep as 1.10 m. Among movement 27's follow-ups, the middle 80% of lateral bounces spanned −0.20 to +0.30 m, forward pace 2.52–4.58 m/s and angle −15.3° to +16.3°. Neither coverage nor reliability qualifies. The eleven follow-up faults were three misses, three rim contacts, three short, one wide and one other by TT1820's estimate.

## How much more could selection buy?

[TT1942](../tt1942_impact_replay/comparison.json) reissued all 26 prior follow-ups from onset and control six. On 19 eligible shots, refreshed servo with recorded optics reproduced all 22 first-change outcomes across both alternatives. Maximum departure velocity discrepancy was below 1e−12 m/s. Prior 9/19, mean 9/19, movement 27 **11/19**, exactly the union over all 38 options. Even perfect selection among these adjustments would leave eight eligible failures on that tape. This motivated [whole-stroke experiments](../tt1943_active_practice/README.md).

[Live runner](../../scripts/experimental/tt1940_live_impact.py) · [Comparison](../../scripts/experimental/tt1941_impact_audit.py) · [Practice replay](../../scripts/experimental/tt1942_impact_replay.py) · [Tests](../../tests/test_tt1940_live_impact.py)

Recheck the retained receipts from the project root with EGL, PYTHONPATH=.:src, one BLAS thread and `.venv/bin/python -m pytest -q tests/test_tt1940_live_impact.py`. Run the TT1940 module with `verify prior`, `verify mean` and `verify reward` in separate processes to regenerate native witnesses. Preserve existing enrollments.
