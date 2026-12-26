# CL1567 · A single pitch decision rarely rescued the next lift

[Protocol](PROTOCOL.md) · [Travel constraint](../../scripts/continual/lift_timing.py) · [Reissue](../../scripts/continual/lift_timing_score.py) · [Results](results.json) · [Tests](../../tests/test_lift_timing.py)

**Reject this use of the response estimate.** Reserving travel until the estimated actuator response could arrive changed 37 of 48 movements and no powered score. Rapid reversals increased. A follow-up enumerating all legal pitch increments at two decision points found one rescue. That rescue failed when the simulated reversal disturbance was removed.

## Does the joint run out of travel too early?

On 155521 in [CL1563](../cl1563_ready_allocation/README.md), an elbow with extra initial range still ran out of upward travel two reads before the third contact. Test a constraint during the movement. From the first forecast period transition, estimate each joint's delay from the first moment of its positive encoder response taps. After each command try to leave eight counts of available travel per remaining exchange before movement would arrive at the optical crossing. Apply the smallest change within the existing step, acceleration, braking and position limits.

Reissue the [CL1557](../cl1557_flight_exchange/README.md) zero histories with [CL1555](../cl1555_flight_switch/README.md) recorded cameras. Start each offer from its original public memory, then refresh the encoder response from each branch's own new motions. Freeze the delay alone at the prior, exchange shoulder and elbow delays, or reset just the delay estimator at each activation. Every arm uses the ordinary adapting pitch motor. Later optical readings, pan, roll and authorization are stale and prior offers were played by the archive. No new active trials.

| Law | Delay estimate | Changed drops | Ordinary | Powered / pairs | Rapid turns, issued / measured | Measured speed / jerk per speed |
|---|---|---:|---:|---:|---:|---:|
| Fixed .62 | No constraint | 0 | 82 | 20 / 0 | 71 / 25 | 16.78 / 579 |
| Fixed .62 | Carried | 19 | 80 | 20 / 0 | 110 / 41 | 16.44 / 592 |
| Fixed .62 | Prior | 22 | 80 | 20 / 0 | 107 / 43 | 16.12 / 609 |
| Fixed .62 | Exchanged | 22 | 80 | 20 / 0 | 110 / 39 | 16.21 / 600 |
| Fixed .62 | Reset | 19 | 80 | 20 / 0 | 107 / 39 | 16.43 / 593 |
| Combined | No constraint | 0 | 88 | 24 / 6 | 75 / 28 | 16.33 / 571 |
| Combined | Carried | 18 | 90 | 24 / 6 | 123 / 43 | 15.86 / 601 |
| Combined | Prior | 22 | 91 | 24 / 6 | 134 / 43 | 15.88 / 609 |
| Combined | Exchanged | 21 | 90 | 24 / 6 | 132 / 42 | 15.76 / 605 |
| Combined | Reset | 17 | 89 | 24 / 6 | 122 / 47 | 15.89 / 602 |

All arms tied on each release, first attempts 1/1/1/1 fixed and 2/1/1/1 combined, median one. Two waits per 24 releases. No triples, fours or eights. Count consecutive upward strikes over 50 mm/s and rise ≥45 mm from contact two before recorded expiry. CL1513 movement windows include the next measurement after the last active write, so turn totals can differ from active summaries. Mean five-axis speed in °/s and jerk/speed in s⁻². Carried issued speed and jerk/speed changed from 25.24 / 684 to 24.58 / 723 fixed, 24.52 / 681 to 24.09 / 741 combined. Mean modeled travel in 500 ms after expiry rose from .47° to .63° fixed and .52° to .88° combined.

On 22 common second impacts per law mean rise remained 57.7 mm and 60.1 mm. On 11 common fixed third contacts the mean went from 27.8 to 27.4 mm and on 13 combined from 36.84 to 36.76. On combined 155513 the third impact climbed 14.8 mm from the second vs 19.6 originally. But lift fell 143 → 97 mm/s and rise 43.0 → 39.1 mm. The motor gave up too much upward speed.

## Could a different decision there have helped?

[Follow-up protocol](FOLLOWUP.md) · [Enumeration](../../scripts/continual/lift_opportunity.py) · [Results](opportunity.json)

Enumerate every distinct legal shoulder, elbow and wrist pitch increment at one public read. Then restore the ordinary pitch motor from the resulting position and rate, keeping recorded optics and short-response inputs. The earlier read has one exchange or less remaining on the revised second-crossing forecast. The later read starts the forecast for the next flight. Both occurred on 22 of 24 offers per law. Each distinct action counts once per opportunity, including the original. The no-action waits are excluded from this table.

| Timing | Law | Legal actions | Actions gaining a hit | Actions costing hits | Offers improved |
|---|---|---:|---:|---:|---:|
| Earlier | Fixed | 39,956 | 0 | 0 | 0 |
| Earlier | Combined | 41,495 | 0 | 7,263 | 0 |
| Transition | Fixed | 12,199 | 53 | 0 | 1 |
| Transition | Combined | 12,773 | 0 | 1,215 | 0 |

Requiring no displaced run across both laws selected no change among all 4,913 common velocity requests and no-op, including each leave-one-installation-out fit. The per-release exception was fixed 155501. Of 729 legal choices, one extra shoulder count was sufficient. With encoder updates restored the second impact was unchanged, third lift rose from 227 to 249 mm/s and rise from 43.36 to 46.57 mm. It kept the pair under ±1 rad/s opening spin variation. Measured turns stayed at seven with none rapid, but measured jerk/speed grew from 519 to 582 s⁻².

## Sensitivity of that one recovery

[Mechanical control](SENSITIVITY.md) · [Reissue](../../scripts/continual/lift_sensitivity.py) · [Results](sensitivity.json)

That one read changed six consecutive shoulder positions by +1, +2, +2, +2, +1, +1 counts. Reissue both resulting tapes with the same initial state at the archive cut. With simulated tool flex, removing the reversal disturbance gave 42.10 → 41.83 mm third rise, reversing it gave 41.43 → 41.16 mm. With a rigid tool and original disturbance it **lost** the pair, 45.36 → 44.94 mm. The result depends on mechanics and the precise scoring boundary. A longer coordinated change warrants more attention than a one-read rescue here.

CPU including children was 13.15 s for the screen, 30.09 s for enumeration and 3.21 s for sensitivity, excluding inspections and tests. From a disposable checkout with CL1555, CL1557 and the three protocols present but generated CL1567 results absent, use one numerical thread.

```sh
python -m scripts.continual.lift_timing_score
python -m scripts.continual.lift_opportunity
python -m scripts.continual.lift_sensitivity
python -m pytest -q -p no:cacheprovider tests/test_lift_timing.py
```
