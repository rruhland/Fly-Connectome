# CL1102 · A better forecast did not raise the online table median

[Protocol](PROTOCOL.md) · [Fresh roster](../tt2430_cl1102_roster/allocation.json) · [Player](../../scripts/continual/inward_play.py) · [Audit](../../scripts/continual/inward_play_score.py) · [Results](results.json) · [Tests](../../tests/test_inward_play.py)

Use the [CL1101](../cl1101_flight_context/README.md) inward correction on follow-ups only. At tick four retrieve the new movement from the existing direct stroke memory. Keep the first four issued rates, distribute the difference across the next four and retain the ordinary limits. Every player uses the same acquired movement, assisted camera forecast, early scalar revision learned across games and recovery. Frozen and cold refer only to the extra correction. Practice used 159 earlier CL909 follow-ups, disjoint from the 24 new opening launches.

| Extra correction | Total | Median | Best | Immediate failures | First / last 12 | Measured jerk/speed |
|---|---:|---:|---:|---:|---:|---:|
| None | 115 | 3.5 | 17 | 0 | 47 / 68 | 947 |
| Prior and ongoing | 111 | 3.5 | 24 | 0 | 40 / 71 | 970 |
| Prior held fixed | 132 | 4 | 22 | 0 | 58 / 74 | 981 |
| Ongoing from empty | 112 | 4 | 18 | 0 | 44 / 68 | 955 |

All 96 games ended on an arm fault. The native reactive opponent returned all 470 legal shots. Each game and physics witness was replayed. Independently recomputed each learned coefficient from the preceding labels by a batch ridge solution. Measured jerk/speed is the average over games in s⁻². The best online streak of 24 was one game, on which the original scored four. Removing that paired advantage leaves a loss of 24. Online lengthened seven starts and shortened ten against original. No comparison passed.

## Why the forecast matters

The [post hoc comparison](../../scripts/continual/inward_shadow.py) reissued each predictor on [identical histories](matched.json) with no changes to the arm. We also checked the realized predictions against the original records. Mean scaled absolute error on follow-ups is shown below.

| History reached by | Scalar only | Prior and ongoing | Prior fixed | Empty and ongoing |
|---|---:|---:|---:|---:|
| Original | .526 | .438 | .438 | .491 |
| Prior and ongoing | .573 | .455 | .472 | .510 |
| Prior fixed | .537 | .419 | .418 | .477 |
| Empty and ongoing | .512 | .430 | .438 | .482 |

The learned predictor beat scalar and empty on all four histories. Continuing after practice was close to frozen on each. The different players faced different later arrivals, and the original stroke bank was trained to respond to an earlier forecast. Closer agreement with later optics does not ensure a reachable or effective corrected movement. Keep this predictor as a diagnostic. Test credit for later flight and actual movement at matched cues before replacing the base player. No qualification claim.

Run `python -m scripts.continual.native_batch inward_play 0 1 2 3` with the committed deck, repeat with `4 5 6 7`, then run `python -m scripts.continual.inward_play_score` and `python -m scripts.continual.inward_shadow`. The one-time allocation was `inward_play_deck`. Recorded CPU 1,892.70 seconds plus 1.99 for the matched comparison.
