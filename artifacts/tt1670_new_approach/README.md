# TT1670 · Returning the wrist on sight works on new table approaches

**The wrist return tracked 128 of 144 centers within 15 mm**, while keeping mean absolute lateral departure speed one tenth of that with a held viewing angle. The original pose still gave the straightest departures.

| Starting pose and behavior | Direct stereo within 15 mm | Including brief forecasts | Mean absolute sideways exit speed |
|---|---:|---:|---:|
| Original | 22 | 41 | 0.016 m/s |
| Hold +0.30 rad roll | 93 | 134 | 0.816 m/s |
| Return on sight | 90 | 128 | 0.082 m/s |

The twelve new approaches crossed four speed and height combinations with three starting offsets and small lateral velocities. Each had a different shoulder phase. The same feed and stroke were replayed under all three conditions. Each column of counts includes the final 12 observations before first contact on each stroke. Observations within a stroke are correlated.

The [TT1623 rule](../tt1623_release_roll/README.md) starts rolled and restores the original angle over five commands after the first paired sight crosses y = −0.73 m. It fired on all twelve approaches. The two rolled players had the same public history through the cue. Native command reissue matched all 36 event sequences and checked the camera support at solver rate. Every incoming ball bounced legally and separated after a single clean contact. No games or legal return rates were scored.

[Plan](protocol.json) · [Outcomes](summary.json) · [Runner](../../scripts/experimental/tt1670_new_approach.py) · [Early forecasts](../tt1671_early_clock/README.md) · [Reproduction](../tt1672_delay_transfer/README.md)
