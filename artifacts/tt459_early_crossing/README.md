# TT459 · Learn earlier movement on right-crossing returns

Two previously untouched wider TT456 openings moved from around −0.65 m at the opposite paddle to the right near baseline. A learner that waits for the usual near-table cue cannot make up this lateral motion. On 15412, stereo already measured rightward flight by tick 51. The ordinary blade still trailed the projected ball by roughly 10 cm near its possible interception.

| Measured mechanical course | 15412 | 6884 |
| --- | --- | --- |
| Incumbent | 0/1, no touch | 0/1, no touch |
| Frozen movement acquired on 15412 alone | **2/3**, opening paid and answered | 0/1, touched fault |
| Width-conditioned adjustment acquired after the 6884 test | **2/3**, exact same game | **1/2**, opening paid and answered |

Entries are legal near returns / actual opponent deliveries in complete physical points. Official landing credit is from [the common rule](../../scripts/experimental/tt_rally_credit.py). Neither initial unearned feed counts. Both acquired openings elicited a real later delivery. No good opponent deliveries or terminal failures were removed. 15412 eventually hit long and 6884's second return landed on its own half.

## Acquisition and what failed

- The trigger needs two consistent inbound stereo observations after observing an outward ball. It extrapolates the lateral ray to a conventional receive depth (−1.51 m) instead of tracking the still-leftward visual position. The body then follows measured joint/reference error, not a tape, target ID or candidate rollout. It starts **21 ticks before bounce** on 15412 and **20** on 6884. The actor never sees a native ball state, known schedule, opponent parameters or successful-example IDs.
- Early registration alone changed 15412 to **22 actual contacts in 24 trials, no legal landing**. The best forward direction grazed the end of the net at x≈+0.92 m, and a number of inward directions fell on the own half. Touch was not the correct proxy for the remaining failure.
- A single additional development family extended the shoulder as the ball approached and tilted the wrist inward. The first actual row paid and became the frozen 15412 movement. The first contact was at x=+0.247, y=−1.447, z=1.077 m, with real ball departure (−0.401,+3.702,+2.913) m/s. The second stage protocol included a native-departure diagnostic for ranking later training attempts, but the first paid so that ranking was never used.
- The independently set-aside 6884 test was run only after that model was sealed. The same movement arrived in time but its departure was (−1.989,+2.601,+2.601) m/s and did not pay. The camera-calibrated face estimate indicated a more inward-facing orientation on the wider ray. After retaining this failed transfer, one extra physical trial on 6884 added about +0.22 rad of measured wrist rotation. With the same actual incoming ball, the first contact position changed by less than 0.5 mm, but its departure changed to (−0.846,+3.465,+2.148) m/s. The ball legally landed at x=−0.140, y=+0.314 m and drew a powered reply. Replaying 15412 with the added width transport preserved every action, event and placement.
- These are **two acquired openings**, not two zero-shot wins. The one locked transfer shows timing and physical contact transfer but not initial legal-return transfer. The response form uses table geometry and a designed feedback phase and gains. The evidence is not a broad improvement claim or a new global rally record.

## Combined with TT458

The combined policy uses the unchanged TT458 late field and the early feedback only when the public crossing cue is present. All **24** original TT456 points were played, including the single start with no far delivery. Controls, events, and placements on **22/24** points are bit-identical to TT458, including all three openings it had just acquired. Only 15412 and 6884 changed. Both changed games independently reproduced all native events, placements and scores by feeding back their issued commands with the actual seeded opponent and no sensory controller.

| Complete 24-point practice reference | Before TT458 | TT458 | TT458 + TT459 |
| --- | ---: | ---: | ---: |
| Actual deliveries with paid opening | 18/23 | 21/23 | **23/23** |
| Legal returns / actual offers | 54/75 | 57/78 | **60/81** |
| Legal returns followed by a powered answer | 52 | 55 | **58** |
| Median legal returns | 1 | 1 | 1 |
| Points with at least 5 legal returns | 4 | 4 | 4 |
| Points with at least 10 legal returns | 1 | 1 | 1 |

This is retention and acquisition on the original practice/reference cohort, not a fresh transfer panel.

## Reproduction

Use the stock TT456 measured point deck and direct G5 entry. All trials retain the same independent native far opponent with unchanged actuator limits. The protocol receipts record the budgets, order and parent hashes. The point files contain the exact issued controls, native events, placements and live public observations. The corresponding models contain the selected feedback parameters and training receipts.

Run the modules below from the repository root with the project Python and EGL environment, one CPU. The first two commands run exclusively on 15412. The separate transfer fixes the boundary before any practice on 6884.

```sh
python -m scripts.experimental.tt459_early_crossing train --core 2
python -m scripts.experimental.tt459_forward_finish train --core 2
python -m scripts.experimental.tt459_forward_finish transfer --core 2
python -m scripts.experimental.tt459_transport --core 2
python -m scripts.experimental.tt459_combined_report --core 2
```
