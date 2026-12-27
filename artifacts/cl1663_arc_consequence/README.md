# CL1663 · Did learning which observations repeat change the score?

[Protocol](PROTOCOL.md) · [Practice](../../scripts/continual/arc_consequence.py) · [Fit](fit.json) · [Evaluation](../../scripts/continual/arc_consequence_score.py) · [Results](results.json.gz) · [Credit protocol](ATTRIBUTION.md) · [Controlled exchanges](../../scripts/continual/arc_consequence_credit.py) · [Evidence](credit.json) · [Tests](../../tests/test_arc_consequence.py)

**Earlier optical experience changed pitch commands in 50 of 72 offers with the incoming body memory held identical. No score changed.** Changing just the body memory altered 12 offers. Neither improved nor displaced a single powered hit. Do not advance this combination to active play.

## Direct action from the forecast

Use the [CL1660 predictor](../cl1660_arc_belief/README.md) of displacement along the image horizontal and vertical gap at the sixth following frame. At each command, use the latest forecast through the first two subsequent slots. Before receipt the added rate is zero. Scale displacement and center gap, then use their signed values, absolute lateral displacement and interaction across four timing functions relative to estimated contact. Practice 16 coefficients on the three pitch rates with the CL1600 motor and CL1613 braking. Preserve all earlier body learning. No additional planning. No future measurements, true contact or physical surface identity in the rate request.

The CL1658 offline practice set is part of the visual prior's training data. With 24 rounds of mirrored perturbations, 230 powered hits became 245 and 41 pairs became 51 on 224 repeated cases. One prior hit was lost. These are in-sample results. The screen uses other releases, fixed camera records, stops and non-pitch commands, with encoder observations recomputed on each movement. Reissue of all 24 original CL1652 tapes matched simulated contact records within 1e−7. The no-forecast player uses a different rate motor from the original CL1652 player.

| Replayed offers | No forecast | Frozen | Reset | Shared | Separate axes | Wrong shared sign | Mean correction |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1555 constant | 20 | 20 | 19 | 19 | 19 | 19 | 18 |
| CL1555 combined | 24 | 24 | 23 | 23 | 23 | 23 | 24 |
| CL1652 carry images | 22 | 22 | 23 | 23 | 23 | 23 | 23 |

All are consecutive powered hits from contact two with upward speed above 50 mm/s, rise at least 45 mm and contact before archived stop. Each row is 24 releases. CL1555 reuses the same release identities on both laws. Frozen uses the regression before optical conditioning. Reset updates from the current flight without retaining optical errors across drops. All arms update the pitch response chronologically, including reset.

Compared with no forecast, shared lost an opening on 155511 and a pair on 155513. It added a pair on 165219 on the first offer, before any use of earlier release memory. The first, middle and last blocks on CL1652 scored 8, 9, 6 vs 7, 9, 6. The pair on 165219 already existed under the original CL1652 controller. Rapid measured turns on this screen rose from 8 to 15. No triples anywhere on the screen.

## Which memory mattered?

The recorded first changes against no forecast can precede the current forecast when earlier movements have changed the body observer. They are whole-policy comparisons. The supplement forks the body posterior at each new offer, holding all previous arm adaptation fixed while swapping only the current optical readout. With reset's body posterior, using the shared optical estimates changed 16, 18 and 16 command histories. Peak differences on those offers had medians of 2, 2.5 and 2 encoder counts. With shared's body posterior the changes affected 16, 18 and 18. Swapping only the initial body posterior while keeping the reset optical estimates affected 3, 2 and 7. All four combinations gave identical scores on every offer. Public detections after a changed action could differ. The recorded Desk marks are unsuitable as a claim of hardware improvement.

In the CL1652 environment, in a copy without generated outputs run the modules under `scripts.continual` in order, `arc_consequence`, `arc_consequence_score` and `arc_consequence_credit`. Recorded CPU seconds were 28.37, 25.18 and 24.92. A first score run of about the same duration failed during JSON serialization of an integer and was repeated without changing scores.
