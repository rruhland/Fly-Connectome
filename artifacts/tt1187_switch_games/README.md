# Answering rapid changes on the next shot

The [TT1180 opponent](../../scripts/experimental/tt1180_switch_partner.py) chooses a new shot at each reception using the actual incoming flight, the preceding crossing and a fresh seeded draw. It samples side, width, pace, depth and arc, then checks candidate paddle motions, predicted legal bounce and timed near-arm reach. It can play behind the arm or into open space. The direct learner never receives that plan. The previous planned schedule is retained as a control.

On the same 12 physical openings the switching partner increased the share of consecutive deliveries with at least two substantial changes from **30% to 81%**. The arm fell from median **4 to 1.5**. Both partners physically answered every legal arm shot. The [earlier, faster variant](../tt1189_early_games/README.md) traded some of that variety and reliability for shorter flights. None of these small panels establishes reliability across the full workspace.

| Measurement | TT1186 scheduled | TT1187 switching | TT1189 earlier |
|---|---:|---:|---:|
| Arm returns, all starts | 70 | 26 | 20 |
| Median complete streak | 4 | 1.5 | 1 |
| Immediate failures | 0 | 0 | 0 |
| Opponent replies | 70/70 | 26/26 | 19/20 |
| Arm answers on later shots | 58/70 | 14/26 | 7/19 |
| Arm answers on multiple changes | 18/21 | 13/21 | 4/11 |
| Arm answers on consecutive multiple changes | 6/7 | 8/13 | 1/3 |
| Arm answers on side crossings | 10/14 | 4/10 | 3/9 |
| Median lateral change | 20 cm | 31 cm | 36 cm |
| Median longitudinal pace change | 0.43 m/s | 1.32 m/s | 0.65 m/s |
| Median height change | 3.5 cm | 10.5 cm | 7.4 cm |
| Median horizontal angle change | 7.1° | 15.5° | 12.7° |
| Median bounce depth change | 14 cm | 22 cm | 21 cm |

The [thresholds and denominators](../tt1185_switch_audit/README.md) count actual shots in the same point. One TT1187 delivery lacked a receive-line record. It remains in the denominator and is excluded from the five delta measurements. Opening deliveries are omitted from changes. TT1187 chose the switch search on 24 of 26 replies and used the core fallback on two. All six untouched replies crossed [previously attained timed patches](../tt1183_switch_reach/README.md). The patch proof starts from a prepared posture. It cannot guarantee the player could reach the same patch from the preceding motion. No arm contact reached 1.25 m in this panel.

[TT1188 native reissue](../tt1188_switch_witness/README.md) reproduced all three panels. [Historical matched partner check](../tt1181_switch_replay/README.md) isolates the change at the first earned delivery. In live rallies after the first change, the opponent and player affect which later shots exist. Comparisons are descriptive.

[Plan](protocol.json) · [Scores and transitions](summary.json) · [Opening identities and coverage](comparison.json) · [Runner](../../scripts/experimental/tt1187_switch_games.py)
