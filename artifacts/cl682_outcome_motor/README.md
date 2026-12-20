# CL682 · Success memory helped against reset, with an inconclusive advantage over frozen

[Protocol](PROTOCOL.md) · [Live policy](../../scripts/continual/outcome_motor.py) · [Audit](../../scripts/continual/outcome_motor_score.py) · [Results](results.json) · [Tests](../../tests/test_outcome_motor.py)

The arm updates a joint inverse on every available transition within a movement. Before starting the next movement split the previous increments by public outcome, and read the practice prior plus the mean of a selected group. All actions depend on current measured state. Each approach still uses the CL641 assisted forecast, direction and ready recovery. Eight consecutive development starts from CL624 for each model.

| Previous movements used | Scores | Total | Median |
|---|---|---:|---:|
| Successful, carry | 2 2 7 3 2 1 3 5 | 25 | 2.5 |
| Successful, reset between starts | 2 3 1 1 1 2 2 1 | 13 | 1.5 |
| All | 2 2 3 3 4 2 1 2 | 19 | 2 |
| Failed | 2 2 1 3 1 3 2 1 | 15 | 2 |
| Earlier CL641 carry | 2 2 4 1 1 2 6 2 | 20 | 2 |
| Earlier CL641 frozen | 2 1 3 4 3 3 4 1 | 21 | 3 |

Success carry gained 12 over reset and six over pooling. Removing the largest improvement left six and two respectively. Compared with original carry it gained five, entirely in the first half. Versus frozen it gained four and zero excluding the biggest gain. The gate failed. Retain the contrast for diagnosis only. No new table qualification. No immediate failures for any new arm. The online controller is exposed to every miss, but the carry readout uses only successful prior movements at the next cue.

Verified 32 complete games, outcome counts at every read, public reissue and independent native replay. The opponent replied to all 72 legal shots using its first choice. In carry 17 of 25 changed multiple dimensions and five did so repeatedly. Carry policy p99 was 1.87 ms with one overrun. The full simulated loop missed 624 deadlines in parallel. Reliability and coverage are unqualified.

Run `python -m scripts.continual.native_batch outcome_motor 0 1 2 3`, repeat for 4–7 to verify, then run `python -m scripts.continual.outcome_motor_score`. Recorded CPU 351.46 s.
