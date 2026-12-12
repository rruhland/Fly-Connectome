# Change contact position and strike speed separately

On the historical TT754 fixed camera stream, the earliest test is at cue +10. Extrapolate to y = −1.53 m. Take shots more than 30 cm off center with at most 8.5 controls remaining. Estimate contact from the already corrected drive, public ball, encoder and reference data, the learned motor response and the optical blade map. No access to the launch, placement, scoring geometry or physical simulator in the readout.

* For a predicted tangential miss distance above 80 mm, aim the center 35 mm toward the ball in the paddle plane.
* Otherwise, for estimated flight range above 3.3 m, request a reduction in normal velocity of 0.25 m/s. Use a linear displacement ramp around estimated contact and keep the orientation target unchanged. The range is the projected departure's longitudinal velocity times a gravity-only time to table height from the current ball height. It is a proxy, not an accurate landing estimate.
* In both cases use TT752's bounded local linear inverse with the original drive and joint limits. The response is computed once. No ranking of possible movements during play.

| TT754 historical wide shots | Original | Directed | Opposite |
|---|---:|---:|---:|
| Center movement | 0/3 | 2/3 | 0/3 |
| Speed change | 7/11 | 11/11 | 7/11 |
| No change | 11/11 | 11/11 | 11/11 |

Each triggered receipt used its exact native prefix through the decision. The control reproduces the recorded award and actions until optical departure. All 42 short tapes reproduce events, duration and award on reissue. The 11 untriggered labels are copied from the native archive. The 25 cases exclude a further wide but slow failure. Historical failures and a preliminary nominal centering test informed the design. A rescued ball may change the entire rest of a game.

[Protocol](protocol.json) · [Report](summary.json) · [Code](../../scripts/experimental/tt758_wide_response.py). Used 118.1 worker CPU seconds. Use [TT756 commands](../tt756_motor_replication/README.md) with `m=scripts.experimental.tt758_wide_response`.
