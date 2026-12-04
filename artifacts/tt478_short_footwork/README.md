# TT478 · Move the far paddle before a short ball arrives

All five unreturned legal arm shots in TT469 clipped the net and then bounced just 0.05–0.36 m from it. The far paddle was roughly 1.60–1.67 m from the net when those receptions began. Only 0.29–0.36 s remained from the first bounce to the second. Sampling more departure directions after normal contact planning failed did not help in TT469.

TT478 forecasts from the **present physical flight** and its native table and net model. On an earned inbound ball with no committed ordinary stroke, a forecast of a short legal first bounce can move the same far carriage forward and sideways, holding the blade center at z = 1.115 m, clear of the short predicted flight. It keeps the normal mass, force, acceleration, slew, collision and referee rules. There is no teleport, catch, home reset, ball impulse or early paddle strike. Once an actual forward net separation or legal bounce provides close-range evidence, it reuses the native same-target solver from the **attained** carriage position and velocity. The existing defensive search remains a fallback with the same finite blade, approach and timing certificate. No later target is silently replaced and initial measured feeds cannot use TT478 staging.

## Matched physical development

**Three of the five** known legal short winners received a genuine new far answer. The previous arm contacts, net events, legal landings and signed controls through those landings matched exactly. All seven available protected ordinary and net-route controls reproduced their entire actions, events and placements, including 29 legal answered arm returns. There were no matched lost replies.

| Diagnostic start | Old → new answer | Carriage depth at preparation onset → actual net-separation replan | Actual near landing after the new far hit |
| --- | --- | ---: | --- |
| 7435 | Miss → legal reply | 1.667 → 0.499 m | x −0.153 m, y −1.054 m |
| 7041 | Miss → legal reply | 1.670 → 0.770 m | x +0.191 m, y −0.901 m |
| 12825 | Miss → legal reply | 1.670 → 0.658 m | x +0.220 m, y −1.029 m |
| 14802 | Miss → miss | 1.667 → 0.740 m | No certified reply |
| 3599 | Miss → miss | Not staged | Very slow net dribbler |

On 14802, the staged paddle could predict many physical contacts and 27 legal outbound first bounces, but none crossed a supported stock near-blade patch. The policy therefore did not release an uncertified ball. This distinguishes physical reach of the far paddle from the requested ability to feed the unchanged near arm.

Independent action-only replay reproduced all three added replies, their matched controls and a protected ordinary point. There were no CAD penetrations in 18,130 checked native samples and terminal states. Each **actual** far separation, rather than its planned preview, generated a timed inward path through a finite stock patch with 17.58–18.60 mm clearance. The historical TT469 and TT464 tapes were not altered. [Canonical matched ledger](matched-ledger.json) · [Native court and reach proofs](verification.json)

## Independent qualification

The known failures are diagnostic only. The independent enrollment freezes 240 new measured opening points and two 120-start reserves. Compact and lateral starts are balanced and disjoint from earlier qualified panels and trials. Each reserve opens only if the complete preceding sample has fewer than 400 eligible **legal arm returns**. Scores and estimated rates are never used to stop early or open a reserve. The candidate plays all assigned points with the identical frozen TT458 checkpoint. A powered answer requires a real far strike and subsequent legal landing. Measured initial feeds, missing feeds and legal arm winners have separate accounting.

This is a candidate-only absolute-rate estimate, not a new paired causal comparison. Historical TT469's observed TT463 rate and actual reply variation are descriptive comparators. We require at least 99% observed coverage on at least 400 real legal arm shots, with actual compact and lateral replies and preserved 10th–90th percentile lateral, depth and speed variation. Whole-game bootstrap and per-shot Wilson intervals are reported separately. A previously measured rich 48-return teacher point is a useful separate stress case, not population evidence.

The first ten representative points survived a host restart. Their assigned cards and compressed receipt hashes are preserved in [the restart checkpoint](qualification-restart-checkpoint.json). The complete run resumed without touching those points. The first block supplied 435 legal arm returns, so neither reserve was opened.

**The pooled observed criterion passed at 431/435 answered legal arm returns (99.08%) over 240 independent points.** Compact was 262/264 (99.24%) and lateral was 169/171 (98.83%). The reported test was pooled across the two width profiles. The game-level bootstrap interval was 98.09–99.79%, and the per-shot Wilson interval was 97.66–99.64%. The result clears the observed threshold, not a guarantee of a true population rate above 99% or improvement in a new same-game paired comparison. The separate earlier TT463 cohort measured 446/451 (98.89%).

Actual reply variation retained 103.5% of the historical central-80% lateral span, 99.9% of its depth span, and 91.5% of its speed span. Five points had a legal initial feed that the far side failed to answer and eleven had no legal initial feed. Those were retained, but do not enter the earned-return denominator. Four actual legal arm returns were not answered, one going to a second bounce and three ending on the floor.

An independent recount of all 240 native event streams confirms 435 legal arm returns and 431 powered answers, with 655 actual far deliveries including initial replies. Eleven of the twelve staged receptions physically yielded a legal reply, and all eleven actual departures crossed a timed finite stock paddle patch. These are exposures under TT478, not eleven causal gains against TT463. Issued-command-only replays on a compact point, a lateral point and the first staged delivery reproduced exact events and placements, with zero CAD penetrations in 8,027 clearance samples including final checks. [Complete qualification](qualification-results.json) · [Independent recount and reach proof](qualification-native-audit.json)

In the separate TT476 teaching-trajectory check, replaying all signed actions on launch 11820 under TT478 reproduced the entire archived **48-return, 48-answer** ordinary point, including every native event and placement. The 48 replies spanned approximately 54 cm of lateral and 50 cm of depth variation. TT478 never needed to stage on that intact point, and the replay found zero CAD penetrations across 37,608 clearance samples including the terminal check. This is a preserved demonstration from a different near controller, not an extra point in the qualifying sample. [Long-point command replay](rich-teacher-11820-native.json)

```sh
python -m scripts.experimental.tt478_short_commission run --core 3
python -m scripts.experimental.tt478_short_verify --core 3
python -m scripts.experimental.tt478_short_resume --cores 1 3
```
