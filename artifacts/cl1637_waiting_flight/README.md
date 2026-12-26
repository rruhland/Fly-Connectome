# CL1637 · What early observations buy on a late start

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/waiting_flight.cjs) · [Active play](../../scripts/continual/waiting_flight.py) · [Reissue](../../scripts/continual/waiting_flight_replay.py) · [Scoring](../../scripts/continual/waiting_flight_score.py) · [Results](results.json) · [Tests](../../tests/test_waiting_flight.py)

**With one extra 33⅓ ms of waiting, keeping recent ball samples gave 19 powered hits against 13 starting the forecast afresh. The original immediate arm scored 23.** Preserve the current observation history. It helps once movement is permitted, but cannot compensate for the entire cost of waiting.

## Active feedback

Use all four [CL1570](../cl1570_settle_credit/README.md) sessions with six drops and a held control each. The [CL1530](../cl1530_stopping_play/README.md) controller carries its own learned encoder response and camera state across offers. Read wrist and external MJPG images on their original schedules. Every new joint command changes the arm, ball and future images. After the original permission, require a second consecutive allowed read in both delayed conditions. Warm keeps the existing history of up to six recent samples. Cold excludes samples received before this new start from the side flight fit. Recent marks can still inform expiry, detection, wrist and lateral estimates. The three arms retain the same practice and update rules.

| Player | Powered hits by room | Total | ≥1 / ≥2 / ≥3 | First drops | Learned choice before impact | Median lead |
|---|---|---:|---:|---:|---:|---:|
| Immediate | 5, 4, 8, 6 | 23 | 18 / 4 / 1 | 2 | 21/21 | 40.0 ms |
| Delayed, warm | 5, 3, 7, 4 | 19 | 15 / 3 / 1 | 1 | 16/21 | 6.7 ms |
| Delayed, cold | 3, 2, 4, 4 | 13 | 11 / 1 / 1 | 2 | 0/21 | −56.7 ms |

All three activated on 21 of 24 drops and none of four holds. Count consecutive impacts after contact one with tool speed above 50 mm/s upward and a rise of at least 45 mm, before expiry. A first-drop total counts powered hits across the four first releases. Lead is relative to actual first contact and refers to the first learned pitch choice. In cold, one to six more exchanges were needed. There were small changes before that choice in 11 cases, up to .439°. The first actual reference change occurred 34.7 ms after impact at the median and once before impact. The early estimates already existed in the original motor. This ablation measures their value within one trial. No additional skill transfer follows.

Cold retained the first-drop win on 157010. Warm lost that win, but improved 157005, 157011, 157012, 157022 and 157023 relative to cold. Its net margin was positive in three rooms and zero in the fourth. Against immediate, warm lost one hit each on 157010, 157021, 157030 and 157033. The first three losses removed a scoring start. The last lost the second powered hit. Later changes include differences in earlier experiences.

On common active intervals, measured rapid turns were 13, 14 and 17 respectively. Each had ten abrupt entries to a visual hold from more than four counts per read. Peak travel during the following 500 ms was 2.844°, 2.707° and 2.700°. Thus the relative gain over cold meets the observation test. None of the players solves stopping or initial delay. [CL1638](../cl1638_prepare_flight/README.md) tests acting on a forecast formed earlier.

## Verification

Reissue 4,200 reads across the two changed arms from stored camera marks and gate decisions. Check every command, encoder, timing, computed optical sample, model feedback and simulated contact. The replay does not rerender the images or recompute their three diagnostic annotations. Separately reissue all actuator inputs including preparation and check the forecast windows against delivered timestamps. No new cue was added and no hardware was involved. Use of the existing research permission in simulation does not test the physical launcher's entire stack.

In the CL1616 environment with the generated outputs absent, run `python -m scripts.continual.waiting_flight G MODE` for G from 0 through 3 and MODE warm and cold. Then run `python -m scripts.continual.waiting_flight_score G` for each group and repeat without arguments. Recorded CPU 373.90 s.
