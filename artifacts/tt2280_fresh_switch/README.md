# Does new feedback improve action choice under rapid changes?

## First fresh panel

[TT2280](online/protocol.json) kept the [TT2260 opponent](../tt2260_low_after_high/README.md) unchanged. We enrolled 12 new measured TT478 openings plus 16 continuation releases in advance. Each role retained independent memory and played to actual arm failure under native physics. The player receives public camera and joint information and the scoreboard. Serves add zero. An opponent miss preserves the streak. The motor uses ordinary TT994 for openings and learns on its ordinary strokes in every role.

Online chooses between TT994 and the direct TT2051 rise on earned replies. It starts with 71 examples of both outcomes on the same inputs, then learns from the public result of the chosen movement. Frozen omits new selector feedback. Cold omits prior paired examples while retaining both movements and acquiring new feedback. Ordinary uses only TT994. [TT2281](summary.json) verified 13,002 commands, memory chains and the first control change between roles.

| Selector | Median | Total | Immediate failures | Physical replies | Large drops | Multi-change | Consecutive multi-change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Online | 1 | 18 | 0 | 18/18 | 1/4 | 3/13 | 0/3 |
| Frozen | 1 | 19 | 0 | 19/19 | 2/4 | 4/14 | 1/4 |
| Cold | 1 | 18 | 0 | 18/18 | 2/4 | 3/13 | 1/3 |
| Ordinary | 1 | 17 | 0 | 17/17 | 0/4 | 2/12 | 0/2 |

Online scores in order were 2, 1, 1, 2, 1, 1, 2, 2, 1, 3, 1, 1. Of 18 actual earned arrivals the arm returned six. The legal fractions were 2/9 for lateral changes, 3/13 depth, 2/7 pace, 3/6 angle, 1/5 rise and 3/12 spin. One reply crossed none of the five bounce thresholds and none were near repeats. No target fallback. Partner impact intervals had 10th, 50th and 90th percentiles of 1.58, 1.74 and 1.86 seconds. Five actual deep shots produced one win, three rim faults and one short return. No actual arm contact reached 1.25 m. A high incoming flight that is missed cannot count as a high contact.

**None of the four roles triggered the new substitution search.** The regular search already produced four large drops on the online path. High preceding rises and depth requests never coincided for that search. This panel fails the prospective test of the new mechanism. It is also too small for qualification or an inference of 99% sustained physical response.

## The cost of an absolute score threshold

[TT2282](../tt2282_selector_floor/summary.json) reissued selector histories. On the second earned delivery of 4921 the scores before new feedback were 0.285 for ordinary and 0.362 for rise. With new feedback they were 0.288 and 0.346. The rise retained an advantage above the 0.05 margin, but its score dropped below 0.35, causing the learner to use the lower-ranked ordinary stroke. That stroke went wide and the matched frozen rise was legal. Withholding just the earlier rise failure on 5981 leg 2 changes the choice. This deletion holds all other factual decisions fixed.

[TT2283](../tt2283_relative_choice/summary.json) removed the absolute floor while keeping the margin. On the TT2280 frozen path, all 19 selector choices matched while the revised rule accumulated feedback. This is a post hoc match to the existing trajectory. It adds no new games. On 142 previous archived approaches where outcomes for both strokes were available, each rule saw only its own chosen outcomes as it proceeded.

| Selector | First 87 | Next 24 | Last 31 | Total |
|---|---:|---:|---:|---:|
| Original online | 53 | 12 | 18 | 83 |
| Relative online | 60 | 13 | 21 | 94 |
| Original frozen | 53 | 13 | 19 | 85 |
| Relative frozen | 57 | 13 | 19 | 89 |

The revised online rule chose the rise 69 times versus 46, gained 12 returns and displaced one. Fixed approaches cannot show how the next incoming shot changes after a different return. These results warranted a fresh live test.

## Second fresh panel

[TT2290](../tt2290_live_relative/relative/online/protocol.json) compared four selectors on another 12 preassigned starts with the identical opponent. Each started its own memory chain. The [TT2291 audit](../tt2290_live_relative/summary.json) verified 13,245 commands and reconstructed the decision scores independently. These two development panels cannot be pooled into a qualification roster.

| Selector | Median | Total | Immediate failures | Physical replies | Large drops | Multi-change | Consecutive multi-change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Relative online | 1 | 19 | 2 | 18/19 | 2/5 | 7/15 | 2/6 |
| Relative frozen | 1 | 19 | 2 | 18/19 | 2/5 | 7/15 | 2/6 |
| Relative cold | 1 | 18 | 2 | 17/18 | 1/5 | 6/14 | 1/5 |
| Original online | 1 | 19 | 2 | 18/19 | 2/5 | 7/15 | 2/6 |

Relative online scored 2, 1, 0, 3, 1, 2, 3, 1, 1, 0, 4, 1. The choices matched frozen throughout. Against the original rule the one changed choice on 7194 failed both ways. Of five first differences from cold, only 6116 leg 2 yielded a save. No selector passed the improvement criteria.

All five low substitutions produced actual large drops. The player returned two, missed two and had one estimated rim fault. Of 18 earned arrivals the player returned eight, including 5/9 lateral changes, 3/11 depth, 7/14 pace, 2/4 angle, 3/6 rise and 3/9 spin. No repeats, near repeats or fallback among received shots. Deep returns stayed weak at 1/6. Partner impact intervals had 10th, 50th and 90th percentiles of 1.52, 1.73 and 1.86 seconds. One high contact. No evidence of full coverage.

All roles encountered the same [partner miss on 11911](../tt2290_live_relative/relative/online/fixed-10.json.gz). The defensive search sampled 6,144 candidates across 12 windows. One passed trajectory checks and forecast a legal bounce, but none had certified arm reach. The partner committed no stroke and the ball bounced twice. The first paid return stayed on the board. A new release earned zero and the arm added three returns before failing. This single miss puts the panel below the 99% response target. Keep the reach check.

## Does the order of experience matter?

[TT2292](../tt2292_memory_span/summary.json) replayed the same 142 isolated approaches from TT2283. The first extra win came on approach 18 against the original online rule and on approach 26 against the relative frozen selector. Resetting to the paired prior every 18 earned arrivals tests whether the apparent advantage requires longer memory than the first fresh panel provided. [TT2293](../tt2293_order_check/summary.json) then shuffled 59 whole launch groups in 32 shared orders, preserving the order within each launch. The sequential covariance update was checked against the original implementation on the chronological and first shuffled orders. Feedback uses only the chosen action. These are dependent comparisons on the same observations.

| Selector | Chronological total | Orders full learning beat it | Mean difference in favor of full learning |
|---|---:|---:|---:|
| Full carry | 94 | — | — |
| Reset every 18 | 89 | 20/32 | +0.66 |
| Wins only | 92 | 8/32 | −1.16 |
| Failures only | 88 | 25/32 | +2.03 |
| Frozen | 89 | 19/32 | +0.69 |
| Cold | 87 | 27/32 | +4.06 |

Full carry ranged from 86 to 93 with median 90. The largest consistent advantage came from prior paired practice. Neither longer memory nor combining both feedback signs met the 24/32 criteria. A single failure can lower the score of a useful movement on other approaches. Before expanding online feedback, test which public error information predicts that the alternative would have been better. Most low shots also lack a robust option in the [tested movement bank](../tt2260_low_after_high/README.md). Keep the current benchmark.

## Reproduction

Use the project virtual environment. Recompute the archived reports with the audit modules and the two test files. For a physical reissue use the supplied protocols, manifests and original start memories. A new design in a clean output directory scans existing allocations and may select a different roster. Use separate processes for play and witness.

```bash
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
python -m scripts.experimental.tt2280_fresh_switch design
for role in online frozen prior cold
do
    python -m scripts.experimental.tt2280_fresh_switch play "$role" 0
    python -m scripts.experimental.tt2280_fresh_switch witness "$role"
done
python -m scripts.experimental.tt2281_switch_audit
python -m scripts.experimental.tt2282_selector_floor
python -m scripts.experimental.tt2283_relative_choice
python -m scripts.experimental.tt2290_live_relative design
for role in online frozen cold original
do
    python -m scripts.experimental.tt2290_live_relative play "$role" 0
    python -m scripts.experimental.tt2290_live_relative witness "$role"
done
python -m scripts.experimental.tt2291_relative_audit
python -m scripts.experimental.tt2292_memory_span
python -m scripts.experimental.tt2293_order_check
```
