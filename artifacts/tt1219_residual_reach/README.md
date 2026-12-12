# Can the arm still reach the ball at release?

**Keep the existing motor.** The arm's estimate of its own miss was accurate, but the additional correction saved no returns. Of the seven rapid shots with no contact, five had predicted offsets above 111 mm. A full 35 mm translation on a fixed plane would still leave the center of the ball outside the 76 mm radius on those five. This geometric comparison does not bound what a larger movement or changed timing might achieve.

| Single-response historical trials | Existing motor | Toward | Opposite | No contact in all three |
|---|---:|---:|---:|---:|
| TT1187 switching | 0/5 | 0/5 | 0/5 | 5 |
| TT1203 prior | 1/5 | 1/5 | 0/5 | 2 |
| TT919, TT934 and TT962 | 1/6 | 1/6 | 1/6 | 4 |

At release, [TT1218](../tt1218_release_forecast/README.md) estimates the remaining offset for the current feedback drive after the existing motor corrections. Select all slow arrivals in the two historical panels with a forecast above 76 mm. Use only the public release packet, previous and current body readings and the existing movement forecast. Apply [TT758](../../scripts/experimental/tt758_wide_response.py) to translate the paddle 35 mm toward the projected crossing while holding its orientation near contact. The independent negative control reverses the change. No player compares simulated alternatives.

Reissue the original signed controls through the last tick before release. Require the current encoders and references to agree. From the same native state execute ten feedback commands or until termination, then hold until the award. This isolated test omits a possible camera stop after separation and later recovery. All original awards and all commands through contact reproduced. Within each trio the three signed tapes were distinct. All 48 matched the arrival and reproduced the result, event digest and duration on reissue. Known historical results, original mount and no complete new games. The blocked fast shot on TT1203 launch 8349 was outside this study.

The first runner stopped at startup because the worker already enabled its court backend. The [original plan](initial-protocol.json) and [corrected plan](protocol.json) preserve the comparisons. The corrected run completed every case in 43.6 process CPU seconds after imports.

[Implementation](../../scripts/experimental/tt1219_residual_reach.py) · [Summary and case hashes](summary.json) · [Tests](../../tests/test_tt1215_signed_intercept.py)

Run `python -m scripts.experimental.tt1219_residual_reach run` with one BLAS and OpenMP thread, `MUJOCO_GL=egl`, `PYTHONPATH=.:src` and core 1 available. Existing cases are checked and reused.
