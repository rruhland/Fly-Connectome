# CL1546 · More varied flights reproduced more of the recorded camera tracks

[Protocol](PROTOCOL.md) · [Active simulation](../../scripts/continual/desk_span.py) · [Independent audit](../../scripts/continual/desk_span_score.py) · [Results](results.json) · [Distance analysis](../../scripts/continual/desk_span_plot.py) · [Breakdown](distance.json) · [Tests](../../tests/test_desk_span.py)

**Keep both exposure clocks. The varied distribution missed the criterion on the stamp-locked one.** On 16 simulated drops in four familiar setups, the number of [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) activations with a similar track rose from two to six on even exposures and four to five when exposures followed the host stamps. The criterion required two additional matches on each clock. These are optical similarities to eight selected records under an earlier controller. They cannot establish that the physical ball or blade changed between drops.

![Comparison of maximum normalized errors over four camera measurements](distance.png)

## Compare drops the way the camera saw them

Use the [CL1508](../cl1508_release_learning/README.md) inward drift and rotation distribution on each launch. On the first two setups, reverse the order of rebound change relative to one another. Repeat that counterbalancing on the next two. Within each of the four setups use four new drops and one held-ball control. Compare .62 throughout against .46 → .69 → .69 → .46 or the reverse. Keep the releases, simulated delays and geometry matched. Exposures are 33.28 ms apart or separated by 32 or 48 ms, with the same host schedule. The actor sees optical observations and encoder feedback. Use [CL1530](../cl1530_stopping_play/README.md) instant, including learning from each current encoder before applying the direct joint motion. Only the evaluator uses simulated contact and setup data.

Use [CL1342](../cl1342_release_path/README.md) marks. A match requires the interval between the first two visible lows to agree within 32 ms, and the lateral shift and apparent rise each within one held ball radius. Also require agreement within half a radius on lateral approach between activation and the first low. Each recording counts once even if several launches are close. A launch can match multiple recordings.

| Exposure | Rebound | Readable / 16 | Inward then outward | Desk IDs matched | Also within 32 ms on first low |
|---|---|---:|---:|---|---:|
| Even | Constant | 14 | 12 | 52, 58 | 2 |
| Even | Varied | 13 | 11 | 51, 52, 53, 56, 57, 58 | 5 |
| Stamp-locked | Constant | 14 | 13 | 52, 53, 54, 58 | 2 |
| Stamp-locked | Varied | 12 | 11 | 51, 53, 54, 57, 58 | 2 |

Post hoc, vary only the interval tolerance to 31, 32 and 33 ms. Even varied matches are 5/6/8 against constant 1/2/2. Stamp-locked varied gives 4/5/6 against 4/4/4. Even varied missed 54 and 55 by .01 and .08 ms at 32 ms. Only one of six matched recordings has support from two or more setups under even exposure, zero of five stamp-locked. Four distinct locked launches accounted for five matches. Future calibration needs continuous discrepancy, missing marks and replication by setup. Avoid fitting a hard threshold to eight examples.

## Did it help play?

Compare instant to a fixed table-trained response with the same brake, and to the practiced CL1442 player with ordinary between-drop response updates and no new brake. All three retain the practiced bounce motor and public camera processing. Count consecutive strikes from contact two with lift above 50 mm/s and at least 45 mm rise. Explicitly count ordinary contacts from the opening through expiry as well.

| Exposure | Player on varied panel | Powered / pairs / triples | Ordinary contacts | Abrupt active pitch changes | Measured rapid turns | Speed °/s | Jerk/speed s⁻² |
|---|---|---:|---:|---:|---:|---:|---:|
| Even | Instant | 9 / 4 / 0 | 52 | 0 | 8 | 18.89 | 492 |
| Even | Fixed | 9 / 4 / 0 | 54 | 0 | 14 | 18.93 | 488 |
| Even | CL1442 | 9 / 4 / 0 | 53 | 26 | 8 | 18.99 | 492 |
| Stamp-locked | Instant | 9 / 4 / 0 | 54 | 0 | 6 | 18.40 | 504 |
| Stamp-locked | Fixed | 9 / 4 / 0 | 51 | 0 | 7 | 18.82 | 487 |
| Stamp-locked | CL1442 | 9 / 4 / 0 | 53 | 21 | 6 | 18.75 | 503 |

Every varied score tied on each launch. Only five of 16 offers scored. Median zero. Offer totals 2/3/2/2 including first and restored conditions. Instant scored 10/9/9/9/8 at 35–55 mm on even exposures and 10/9/9/9/9 on the locked clock. At .46 all eight reached a second contact on each clock but rose just 12–25 mm. At .69 three of eight left before contact two. The other five all powered the second strike. The two regimes have different failure modes. The .62 comparison scored 15 powered hits on each clock with 65 and 66 ordinary contacts.

Movement uses the shared active window across the three varied players, with five measured axes and a rapid turn defined by reversals at most three reads apart above 3°/s. The brake removed 47 abrupt pitch changes during active movement. Permission expiry still freezes the command immediately. Smoothness at a real stop remains unresolved.

All 128 simulated releases activated, all 32 holds stayed inactive. Zero invalid grants and no counted hits after expiry. The audit reproduced 2,880 active decisions from delivered optical inputs, checked 23,232 actuator receipts and checked the exposure clocks. The players and clocks share launches. This is a development stress comparison with supervised starts, without physical or qualifying play.

Run `python -m scripts.continual.desk_span G` for G from 0 to 3 with the generated files absent. Then run modules `scripts.continual.desk_span_score` and `scripts.continual.desk_span_plot`. One numerical thread. Completed generation used 773.05 CPU seconds including children, verification 52.50 and the post hoc analysis 1.00 excluding inspections, plot drafts and tests.
