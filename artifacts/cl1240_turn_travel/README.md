# CL1240 · Earlier movements help predict how far the arm travels after reversing its target

[Protocol](PROTOCOL.md) · [Model](../../scripts/continual/turn_travel.py) · [Replay](../../scripts/continual/turn_travel_score.py) · [Tests](../../tests/test_turn_travel.py) · [Results](results.json)

**Keep the ordinary joint response update.** The extra state correction failed. In 16 of 26 commanded turns during [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) attempts 51–58, the arm continued at least another half millimeter against the new request on the next read. The response learned from earlier attempts identified 14 with four false calls. The frozen response identified 14 with six false calls. This measures the direction of travel after a command change. [Actual abrupt joint reversals](../cl1195_profile_turns/README.md) are a different event.

Mean absolute lift error in mm across the next three encoder reads, in local Ready coordinates. The columns use the same windows. Eight taps per joint for the earlier response models. The last two columns use separate regressions per horizon and axis with penalty 2 on residuals from the frozen prior. A hold means three unchanged commands with recent movement requested.

| Source and window | Count | Zero movement | Table frozen | Opening updates | All updates | Command regression | Plus measured state |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real turns with history from 41 | 26 | 2.435 | 1.825 | 1.398 | 1.275 | 1.404 | 1.435 |
| Real turns reset at 51 | 26 | 2.435 | 1.825 | 1.531 | 1.417 | 1.611 | 1.639 |
| Real holds with history | 27 | 1.314 | 1.337 | 1.489 | 1.318 | 1.325 | 1.238 |
| Real holds reset at 51 | 27 | 1.314 | 1.337 | 1.395 | 1.255 | 1.341 | 1.218 |
| Simulated turns | 278 | 4.887 | 1.980 | 1.259 | 1.039 | 1.408 | 1.201 |
| Simulated holds | 124 | 2.155 | 1.720 | 1.365 | 1.267 | 1.576 | 1.479 |

The full update improved over frozen on seven of eight real attempts and over resetting on five. After removing the best contributing attempt, the remaining gains averaged .478 and .084 mm. At three reads alone the full update cut error from 2.60 to 1.65 mm. Its mean errors across horizons were .150°, .121° and .124° on shoulder, elbow and wrist. No hold benefit over predicting zero movement. Eleven real hold candidates lacked three future reads.

In [CL1238](../cl1238_compact_transfer/README.md) we used only the reference play trace, excluding warmup and preparations. Start from rest relative to the first read in each trace and learn across offers within each room. Mean turn error on the first offers was 1.71 mm across learned models. On the later 244 turns, full updates reached .945 vs 2.018 frozen. Continued travel occurred on 237 of 278 turns overall. Three turn and three hold candidates lacked enough reads.

These overlapping windows are descriptive. Later commands are given for the corresponding horizons and may reflect subsequent feedback. No later measurements enter the forecast. The test cannot measure paddle deflection, establish safety or predict another action's outcome. No new physical trial.

Run `python -m scripts.continual.turn_travel_score` with the published Git object available. Python CPU 1.53 s.
