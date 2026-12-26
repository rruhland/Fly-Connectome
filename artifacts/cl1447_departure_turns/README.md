# CL1447 · When did the extra rapid reversals occur?

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/departure_turns.py) · [Tests](../../tests/test_departure_turns.py) · [Event records with hashes](results.json)

**Most excess on the livelier online runs came after the last physical contact.** A lateral camera cue gave earlier warning than losing table support. No alert passed the full screening criterion. Keep protections intact. This is a localization study of [CL1442](../cl1442_renew_motion/PROTOCOL.md), without active intervention.

Each comparison covers 32 simulated releases matched to the prior player, plus four inactive holds. Counts reproduce CL1442 exactly. Pairs in cells give issued / measured rapid events across all five joints. Deltas partition each player's own trajectory by the last consecutive powered contact (or the first encounter on zero) and the final physical contact. The last column includes flight away from the paddle and potentially useful restoration.

| Surface and profile | Paired s | Renewed | Prior | Δ through scoring prefix | Δ later through last contact | Δ after last |
|---|---:|---:|---:|---:|---:|---:|
| Livelier online | 28.77 | 61 / 27 | 24 / 18 | +3 / +1 | +10 / 0 | +24 / +8 |
| Livelier frozen | 29.10 | 53 / 25 | 12 / 14 | +7 / +2 | +15 / +2 | +19 / +7 |
| Original online | 23.37 | 102 / 29 | 84 / 31 | +2 / 0 | +1 / −8 | +15 / +6 |
| Original frozen | 21.67 | 77 / 28 | 82 / 30 | 0 / +1 | −10 / −4 | +5 / +1 |

- Livelier online added 10 shoulder, 13 elbow, 12 wrist and two roll requests and 2, 4, 3 and zero measured events respectively. Of 61 issued events, 55 were under renewal, 14 on or one read after a change in observed encounter count. The seven gain seeds contributed only +11 / +1 and the one displaced seed −1 / 0. Unmatched suffixes add 7 / 3 renewed versus 0 / 1 prior here, zero elsewhere.
- Of the 27 measured events, 11 followed a rapid issued reversal by one to four reads on the same axis and direction, nine followed an ordinary reversal and seven lacked a match. Prior counts were 9, 5 and 4. Measured events may already be in flight when the last contact occurs. The hindsight limit of 34 issued events strictly after the last physical contact versus ten prior cannot establish actual savings.

## What could a public observer know?

Matched events at or after the first alert for commands and strictly later for measured motion. Each cell gives renewed versus prior counts. Tests run independently without changing commands.

| Surface and profile | First table support loss | Observed lateral exit | Projected lateral exit |
|---|---:|---:|---:|
| Livelier online | 8 / 0 vs 0 / 1 | 21 / 7 vs 5 / 3 | 22 / 9 vs 4 / 3 |
| Livelier frozen | 12 / 1 vs 0 / 0 | 16 / 8 vs 3 / 4 | 19 / 9 vs 3 / 5 |
| Original online | 10 / 1 vs 16 / 1 | 19 / 7 vs 16 / 3 | 21 / 8 vs 15 / 6 |
| Original frozen | 12 / 3 vs 25 / 2 | 16 / 5 vs 21 / 4 | 14 / 5 vs 16 / 3 |

[CL1443](../cl1443_desk_window/README.md) ordinary table support loss precedes a scored contact on original seed 142013 in all four players. No descending negative-height alert occurred. The union therefore equals support loss.

**Exploratory lateral cue.** After the initial tests, use the [CL1253 radius](../../scripts/continual/drop_start_score.py) directly on observed |y| > 76 mm. This is a proxy in camera coordinates. Across 256 archived releases it fired 167 times with no later contact. Livelier online had 27 alerts. Of seven later measured events, five had a matching issued reversal at or after that alert. Removing all flagged issued events from both sides would still leave +21 here and +28 frozen, missing the half-excess screen. Projecting outward motion to the current public impact forecast flagged one scoring prefix early on original frozen seed 142029.

Test a smooth recovery after observed lateral departure in simulation, accounting for camera bias, arm position, actual response and displaced contacts. A held command changes later measurements and may itself be abrupt. No hardware or safety inference.

Run `.venv/bin/python -m scripts.continual.departure_turns` from repository root to verify all rows and hashes, then `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_departure_turns.py`. Standard library replay took 2.35 CPU seconds. Three tests passed. In results, learner and reset denote renewed and prior respectively for each mode. Event i is the zero-based index in the original trace.
