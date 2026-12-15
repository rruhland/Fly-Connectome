# CL052 · A rising ball near the net can still bounce before the arm

[Plan](PROTOCOL.md) · [Correction](../../scripts/continual/upward_crossing.py) · [All forecasts and changes](results.json)

The TT1730 forecast at normal stroke commitment can treat a rising ball as one already past the table bounce. When reading earlier at y = +.10 m the ball can still be rising toward its apex. Solve for the downward intersection with the table even for upward motion. Apply the bounce only if its time precedes the receive plane. This is a change only to the new early forecast. Later targets remain unchanged.

| Panel | Arrivals | Prior → corrected error (mm) | Higher identified | False alarms | Lead (ticks) |
|---|---:|---:|---:|---:|---:|
| TT2260 | 25 | 60.0 → 39.0 | 10/11 | 2 | 11 |
| TT2290 | 18 | 110.7 → 32.4 | 8/8 | 0 | 10 |
| Stand | 21 | 37.7 → 28.5 | 8/8 | 0 | 10.5 |
| Separate TT1605 | 23 | 64.0 → 34.4 | 10/10 | 4 | 8.5 |
| Separate TT1652 | 28 | 59.8 → 27.7 | 17/18 | 2 | 10 |

Every arrival had a cue. No launches were excluded for overlap. In the separate 51 cases exactly two forecasts changed. On 6670 leg four the old and corrected heights were .378 and 1.059 m against the later 1.108. On 13645 leg two they were .126 and 1.032 m against 1.029. Together those changes halved mean disagreement from 61.7 to 30.7 mm. The classification recovered just one higher arrival. Precision 27/33 and nine ticks median lead both fell short of the requirements. Stop the switch to a high stroke based on this cue. Preserve the correction for future pre-bounce forecasting. Reproduce with `.venv/bin/python -m scripts.continual.upward_crossing` and PYTHONPATH=.:src.
