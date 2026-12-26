# CL1341 · What previous flights contribute to the next drop

[Protocol](PROTOCOL.md) · [Control](../../scripts/continual/flight_credit.py) · [Verification](../../scripts/continual/flight_credit_score.py) · [Results](results.json)

**Remembering flight outcomes reduced sideways drift on both panels. It helped most after the original grip and joint responses returned.** During the intervening exchange it lost two powered hits.

Change only the preparation estimate. The control keeps the original active calibration and uses relative wrist appearance to infer pitch. The online player can also retrieve a pitch correction from a previous flight at a similar wrist appearance. This uses public observations of the ball and arm and can learn from a miss. Both continue all other adaptation, including current camera revision during movement. All eight first traces matched exactly. No current flight result enters its own preparation. These are two existing development panels.

| 32 drops each | Arm exchange, control | Arm exchange, online | Short, control | Short, online |
|---|---:|---:|---:|---:|
| Prior flight used | 0 | 27 | 0 | 28 |
| Mean absolute sideways speed after first contact (mm/s) | 167 | 130 | 158 | 105 |
| Third contact including passive | 12 | 20 | 22 | 24 |
| Powered seconds | 22 | 22 | 19 | 18 |
| Consecutive powered pairs | 5 | 9 | 0 | 1 |
| Total powered hits | 27 | 31 | 19 | 19 |
| First drop hits | 4 | 4 | 2 | 2 |
| Hits on drops 1–3 | 12 | 14 | 7 | 7 |
| Hits on drops 4–6 | 7 | 5 | 7 | 7 |
| Hits on drops 7–8 | 8 | 12 | 5 | 5 |
| Hits by room | 11,4,5,7 | 12,5,5,9 | 6,4,6,3 | 5,4,6,4 |
| Edge exits | 27 | 23 | 21 | 14 |

- [Arm exchange](../cl1336_changing_arm/README.md) gained powered seconds on 133612 and 133616, lost 133613 and 133631, retained all five pairs and gained four. Both missed the same three activations. Matched over 20.60 s, rapid reversals fell from .73 to .49/s while median jerk per speed rose from 473 to 491/s².
- [Short drops](../cl1339_short_follow/README.md) lost the single on 133005 and gained a follow-up on 133031. The grip changes on this panel, with the arm response held constant. All released drops activated. Over 22.17 s, rapid reversals fell from 1.31 to 1.26/s and jerk per speed rose from 502 to 505/s².
- No triples, held activations or sustained warnings. A powered contact requires upward paddle speed >50 mm/s and rise ≥45 mm starting with contact two. Cumulative effects include changes in later observations. The data support a benefit from flight memory on repeated configurations. They give no evidence of a first-drop advantage or reliable adaptation immediately after a combined change. Four rooms per condition and no live hardware.

Run `python -m scripts.continual.native_batch flight_credit 0 1 2 3` then repeat with slots 4–7. Run `python -m scripts.continual.flight_credit_score 0`, repeat with 1, then run without an argument to combine. Recorded generation 344.34 CPU s and verification 105.32 s excluding external processes.
