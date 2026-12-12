# TT1230 · Using the bounce model to adjust the paddle angle

**Keep the original stroke.** The correction saved one return and lost both previously successful rapid replies on which it activated. The forward component of exit velocity increased in nine of twelve pairs. That increase alone did not guarantee a legal return.

| Historical replies | Edited | Original legal | Edited policy legal | Saved | Lost |
|---|---:|---:|---:|---:|---:|
| [TT1189 earlier](../tt1189_early_games/README.md) | 11 | 7/19 | 6/19 | 1 | 2 |
| [TT1187 switching](../tt1187_switch_games/README.md) | 1 | 14/26 | 14/26 | 0 | 0 |

The [bounce skill](../../scripts/experimental/tt1067_return_skill.py) supplies a frozen encoder-to-paddle map, the arm's differential response and a normal restitution estimate of 0.770. These priors came from earlier table-tennis observations. The pilot uses no updates from paddle-bouncing trials.

Eight control ticks after ordinary onset, the correction checks the public camera estimate for a low ball approaching at least 3.8 m/s toward the arm. It projects the flight to y = −1.50 m under gravity and treats a descending low reading as a rebound. It assumes that the current paddle orientation persists and that the blade moves forward at 1 m/s and upward at 0.5 m/s. A single linear calculation adjusts the face normal to reduce the predicted shortfall below 2.6 m/s forward exit speed, with penalties for changing the blade center and transverse exit. The arm adds the bounded adjustment for up to six ticks. No candidate shots are simulated by the player.

In the last common frame before contact the encoder model estimated less upward tilt on all 12 pairs, with a median reduction of 1.8°. The estimated blade center also rose by a median 6.3 mm and a maximum 40.5 mm. The correction did not isolate the effect of angle. The median paired change in actual forward separation speed was +0.35 m/s. On one lost return, forward speed rose from 2.16 to 5.44 m/s.

These are matched historical branches selected after reviewing the earlier outcomes. Both alternatives restored the original public memory and reobserved live camera and encoder feedback. All 12 original active command sequences, contact ticks, separation speeds and awards were reproduced. The other 33 approaches retained their archived results. Referee records located the diagnostic frame and scored the branches. The player received no physical contact information. The two panels share opening assignments, and there are no fresh streak estimates.

[Plan](protocol.json) · [Results](summary.json) · [Pilot](../../scripts/experimental/tt1230_rebound_normal.py) · [Command replay and geometry checks](../../tests/test_tt1230_rebound_normal.py)
