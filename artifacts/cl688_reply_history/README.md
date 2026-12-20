# CL688 · Side becomes readable after contact, steepness was hard to anticipate

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/reply_history.py) · [Evidence](results.json) · [Tests](../../tests/test_reply_history.py)

Replicated early_vision's exploratory projection of the first inward public reading to y = −1.53 m. Score only packets strictly before the ordinary cue. Exclude the opening after every restart including the free serve in CL651. Compare with the later cue and, on successful follow-ups, the folded base reference five ticks before rounded forecast. The direction for this posture is opposite to projected lateral position.

| Roster | Later side from raw / projected | Prior successful pan from raw / projected | Median lead in cycles |
|---|---|---|---:|
| CL488 | 56 / 92 of 98 | 39 / 69 of 74 | 10 |
| CL523 | 26 / 39 of 41 | 12 / 20 of 23 | 10 |
| CL624 | 39 / 72 of 79 | 27 / 51 of 58 | 11 |
| CL651 carry | 29 / 50 of 53 | 14 / 26 of 29 | 12 |

Before incoming vision, query local probability estimates at previous legal credit. Combine two previous received cues with outbound evidence and its four-cycle change. Start with 140 CL488 and CL523 examples. Read before writing each completed game. For this comparison include follow-ups whose first inward sight coincides with the cue. These development archives are separate by launch. The readout uses the public cue estimates computed by the assisted historical player.

| Model | CL624 steep Brier / side correct of 81 | CL651 steep Brier / side correct of 53 |
|---|---|---|
| Combined online | .0910 / 48 | .0795 / 36 |
| Outgoing only | .0908 / 48 | .0826 / 32 |
| Previous cues only | .0904 / 52 | .0784 / 35 |
| Frequency | .0900 / 40 | .0859 / 25 |
| Frozen | .0917 / 44 | .0803 / 35 |
| Cold | .0929 / 38 | .0841 / 28 |
| Shifted labels | .0907 / 36 | .0867 / 24 |

No combined warnings at .25. Six of eight and five of five steep approaches allowed at least eight cycles. Only one of the 13 took ≥30 cycles from award to inward sight. The CL687 selected low set gave a very different impression, though the steep proxy and teacher elbow label differ. Steep shots accounted for 6 of 22 and 5 of 24 follow-up failures. Most faults have other causes. Stop this predictor. The first-inward projection is useful for reading side and gives no assurance of enough physical time for a particular movement. No new physical trials here.

Run `python -m scripts.continual.reply_history`. Primary implementation. CPU .69 s, median / p99 combined read 242 / 757 µs excluding capture, cue construction and actuation.
