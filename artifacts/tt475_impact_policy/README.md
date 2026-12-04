# TT475 — learning useful outgoing motion

The learned direct controller rescued four previously failed, physically identical openings on 16 new complete points. All four earned a powered reply. It also spoiled two previously legal openings, one an outright winner. Across complete points the original controller scored **14** legal returns and the learned controller scored **11**. Both medians were zero. The correction is **not promoted**. The experiment establishes that new departures can be learned and reproduced on unseen openings, not that typical rally performance improved.

## Why this controller

In the previously completed TT469 reference, the 451 legally returned balls separated from the blade with median forward/upward speeds of 3.94/2.88 m/s. The 100 touched own-half faults separated at 2.80/1.98 m/s instead. Thirty-one of 48 touched floor faults actually traveled backwards after the contact. In separately archived public stereo, 229 earned returns had median measured height 1.428 m when visible at the farther outgoing plane, while 31 visible own-half faults had median 1.145 m. The latter paths were commonly already descending between the outgoing planes. A missing public outward track is not a measured backwards departure. No TT469 measurement or private flight state entered learning or motor control. See `departure-census.json` for the native and optical source counts, their masks and immutable hashes.

The near player is the existing fixed-body TT458/TT444 direct actor. The same real TT463 far player supplies every arm's points. The new controller adds a forward, upward and face-rate correction to the currently issued joints. The inverse is a five-axis regularized solve using the TT395 public camera-to-encoder board calibration and TT429 measured short actuator effects. It refreshes the available response from the actual encoders and current camera-relative separation, is amplitude/rail-limited, and emits one direct command. It has no planner, contact clock, fixed future pose, hidden pose or action queue. The public cue cut is for matched data collection only. The held actor has no cut clock and acts again on every later suitable receive.

The sealed selector used 24 new completed baseline points to find ten distinct releases with touched practice strokes. A signed factorial direction here means an early/late blend of observed forward/upward/face-rate corrections, not a named stroke or a desired ball target. There were exactly 60 native comparisons on actually reached points, each sharing all earlier issued joint commands and the incoming fingerprint. Counts include all commanded signs and all missed or unknown outgoing outcomes. A real own legal landing gives full credit even if the far player cannot respond. The low-weight feedback from visible outward travel and plane height ranks otherwise sparse outcomes, while actual lost prior legal returns get an explicit additional cost. The learned map comes from the pooled signed differences, not from selecting case IDs or looking at held games.

## Actual acquisition

| Reached training family | Exact physical alternatives | New legal and powered | Retained legal |
| --- | ---: | ---: | ---: |
| Touched, visibly outward and short | 24 | 6, all on one release | — |
| Touched floor, reverse or outward unconfirmed | 12 | 0 | — |
| Previously paid controls | 18 | — | 13 |
| Touched but public outgoing unknown | 6 | 2, both on one release | — |

All 60 altered issued controls and still touched. In the 15 signed pairs with both outward heights visible, the median absolute difference at the far optical plane was 83 mm. This is not an estimate of accuracy, merely causal motion. The four-clock vs eight-clock median absolute displacement inferred from the calibrated encoders was 1.2→7.5 mm forward and 2.6→11.2 mm up. The actuators were not inert. Nevertheless one own-half failure gained 180 mm of outgoing plane height and still landed short. In the floor group a sign sometimes changed the terminal fault type or direction without producing a legal return. In particular one training floor fault was actually backwards before the intervention and one was forward but steeply downward and optically unconfirmed. Pooling those two outcomes as a distinct descriptive group does not establish a common cause.

The single pooled map kept all three paid control receipts and repeated both newly scored training strokes after exactly the same incoming ball. These were the third physical receive of 7768 and the fifth of 2792. Both were answered by the independently reacting far player. The three signs on 7768 and their opposites all earned with materially different motion. The gain does not identify one universal signed correction. On 2792 only two of the exploration signs earned, both on the negative side, and all three positive signs still ran into a fixture. The single fitted map was frozen at this gate. The fixed practice took 104 CPU seconds for baseline points and 346 for the signed contrasts, excluding packaging and fitted-map reissues.

## Untouched full-point transfer

Sixteen assigned cases were kept before any practice outcome, from new measured records disjoint from the practice releases and the descriptive TT469 panel. Request x quartiles in the compact and lateral draws were balanced in allocation. Actual received volumes, which are not identical once earlier controls differ, are in `held-independent-audit.json`.

| Actual metric | Original | Learned |
| --- | ---: | ---: |
| Complete assigned points | 16 | 16 |
| Playable opening delivered | 14 | 14 |
| Legal openings | 5 | 7 |
| Zeros among playable points | 9 | 7 |
| Legal own returns | 14 | 11 |
| Powered replies after legal own return | 13 | 10 |
| Points won by an unanswered legal return | 1 | 1 |
| Touched / untouched arm faults | 11 / 2 | 10 / 3 |
| Median legal returns | 0 | 0 |
| Points with ≥5 / ≥10 legal returns | 1 / 0 | 0 / 0 |
| Compact / lateral total legal returns | 8 / 6 | 3 / 8 |

The paired own scores in the sealed order were `[0,4,5,0,0,0,1,0,0,1,0,0,0,0,3,0]` and `[0,0,1,0,2,2,0,1,0,2,0,0,0,0,1,2]`. Five scores rose, four fell, seven tied. The paired mean changed by −0.188 with an approximate bootstrap interval of [−1.125, +0.625] releases⁻¹. These 16 are not a reliability certification or region-specific promotion test.

All 14 playable opening inputs had exactly matched native feed and previous joint commands. New opening returns on 4328, 9864, 11832 and 9512 were all answered. The latter three rescued own-half faults. On 4328 a steeply downward floor failure changed from +0.10/−3.15 to +3.35/+3.29 m/s forward/up. The 11832 and 9512 rescues actually *reduced* forward speed while gaining lift. Newly lost openings on 4712 and 5048 had paid before, with 5048 winning the point. Three shared paid openings and five shared failed openings remained. The shortened 5→1 and 3→1 points still made their first return, so neither is explained by a lost opening. There were no matched later inputs after the altered first departures. It would be misleading to label those losses as proof of forgetting the identical downstream motor action rather than loss of dynamically induced continuation. Two measured starts ended before any playable opening in each role. There were nine unmaterialized *later* requests without an actual legal arm feed in each role. These are distinct from the two no-opening cases and the one native opponent miss after a legal arm return.

The practical lever is to learn *which* of the actually distinct contacts gives useful continuation, rather than universally boosting closure. An independently tested next controller could keep incumbent skill and use the measured relative blade/ball motion to choose an alternative only when the incumbent really lacks support. The four exact unseen initial gains make that a real acquisition target. But neither a footprint-only gate nor simply preferring a higher observed departure accounts for the own-half failures or later divergence. This experiment supports collecting complete downstream reward around new actions, not sweeping this gain or relabeling a good-looking flight as a win.

## Reproduction

From the checkout with its native environment and single-thread BLAS, run modules in this order. The scripts validate pinned protocol bytes and resume from saved release boundaries. The final command is gated on the same-receipt physical test; when all 32 held points already exist it only reports. The report wrapper handles an older audit helper that incorrectly rejects legal native separation events trailing a point award within one physical step. No motor or opponent decisions change.

```sh
python -m scripts.experimental.tt475_outgoing_census
python -m scripts.experimental.tt475_impact_policy practice
python -m scripts.experimental.tt475_impulse_learning seal
python -m scripts.experimental.tt475_impact_policy collect
python -m scripts.experimental.tt475_impulse_learning derive
python -m scripts.experimental.tt475_impulse_learning sense
python -m scripts.experimental.tt475_effect_report --play-held
python -m scripts.experimental.tt475_effect_report
```
