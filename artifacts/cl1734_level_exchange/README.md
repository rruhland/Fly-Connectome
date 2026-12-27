# CL1734 · Leveling alone can cost a lift

**Changing just the resting blade angle on the original joint movements reproduced all three nominal losses of the drift learner.** It gained two powers and lost three. Its mean absolute sideways speed after the first contact fell from 55.6 to 36.5 mm/s. The speed of the paddle under the ball at contact two barely changed on average, from 161.2 to 162.9 mm/s. One returning ball landed much closer to the middle, where the rotating blade was moving too slowly. Keep the existing player.

[Protocol](PROTOCOL.md) · [Crossed replays](../../scripts/continual/level_exchange.py) · [Results](results.json.gz) · [Post hoc check](SPEED_CHECK.md) · [Speed calculation](../../scripts/continual/level_exchange_speed.py) · [Speed data](speed.json.gz) · [Chart code](../../scripts/continual/level_exchange_plot.py) · [Tests](../../tests/test_level_exchange.py)

![Height, speed and face radius over 13 arrival times on four simulated drops](crossings.svg)

### What changed at contact

The 20 later drops use the four simulated setup histories from [CL1730](../cl1730_readiness_margin/README.md), including actuator changes and restoration. The other four attempts were identical first offers. All values below are simulator diagnostics. At nominal timing, compare the original, the same movement with only the resting pitch adjusted, and the full learner from [CL1726](../cl1726_adaptive_level/README.md).

| Later drops, mean over 20 | Original | Angle alone | Full learner |
|---|---:|---:|---:|
| Absolute outgoing y speed, contact one, mm/s | 55.6 | 36.5 | 36.7 |
| Absolute outgoing y speed, contact two, mm/s | 100.4 | 69.2 | 66.5 |
| Normal speed at contact two, mm/s | 161.2 | 162.9 | 160.5 |
| Absolute change in that speed from original, mm/s | 0 | 4.0 | 18.3 |
| Rise at contact two, mm | 87.0 | 87.6 | 86.9 |
| Absolute change in contact two time, ms | 0 | 0 | 3.67 |

Drift decreased in three setups with angle alone. On setup four, absolute first drift rose from 15.2 to 18.7 mm/s. Three examples show why mean drift and mean lift miss important changes. The speed decomposition was added after seeing the crossed results.

- **172611, weak rebound.** The first scored rise dropped from 45.5 to 44.5 mm at exactly the same instant. The blade center contributed 2.1 mm/s more along the normal, but the rotating face contributed 8.7 mm/s less. The full learner reached 43.2 mm. Changing the starting position alone also lost this lift.
- **172614, lively rebound.** First and second outgoing drift improved from 48 and 76 to 14 and 19 mm/s. The fourth physical contact moved from 65 to 32 mm off center and arrived 7 ms earlier. Center motion contributed 46.2 then 40.5 mm/s. Rotation at the contact point contributed 27.0 then 3.0. The combined speed fell from 73.1 to 43.5, short of the required 50 even with 65 mm rise. The full learner reached 48.8. Both timing and impact position changed.
- **172630, lively rebound.** First drift rose from 1 to 35 mm/s. The fourth crossing moved from 45 to 97 mm off center on an extended plane. The usable radius is 76 mm. Every variant with that angle missed this lift at nominal timing. All four variants with the original angle kept it.

### Starting height also matters

On **172624**, angle alone earned two powers at every offset. The actual preparation lowered the face 6.69 mm. At the latest tested arrival, translating the original joint movements to that preparation shifted the first scored contact from 515.0 to 523.3 ms. Its speed fell from 51.1 to 44.5 mm/s with no target clipping on this movement. The full learner reached 47.3 there. Both earned the pair at nominal timing.

For each launch take the minimum across 13 arrival times spaced at 600 Hz over ±10 ms. The final column also takes the minimum over the original, zero and opposite shoulder disturbance. Entries show total consecutive powers for 45 / 50 mm minimum rise. Start at contact two and require local upward speed above 50 mm/s before the common expiry. The reach column counts drops at nominal 45 mm. None reached four or eight. Nominal first attempts earned 1 / 1 / 1 / 3 in every variant.

| Factors from drift learner | Reach 1 / 2 / 3 | Nominal | Timing minimum | Timing and disturbance minimum |
|---|---:|---:|---:|---:|
| 000 Original | 23 / 10 / 3 | 36 / 34 | 30 / 30 | 26 / 26 |
| 001 Movement | 23 / 11 / 3 | 37 / 34 | 30 / 30 | 26 / 26 |
| 010 Position | 22 / 9 / 2 | 33 / 32 | 28 / 27 | 25 / 25 |
| 011 Position and movement | 22 / 10 / 3 | 35 / 33 | 31 / 30 | 26 / 26 |
| 100 Angle | 22 / 12 / 1 | 35 / 33 | 33 / 31 | 29 / 29 |
| 101 Angle and movement | 23 / 12 / 2 | 37 / 34 | 32 / 32 | 29 / 29 |
| 110 Angle and position | 22 / 12 / 1 | 35 / 33 | 31 / 29 | 27 / 27 |
| 111 Full learner | 22 / 13 / 1 | 36 / 33 | 30 / 29 | 27 / 27 |

The timing minimum with angle alone gained four powers and lost one at 45 mm. The setup deltas were +2 / +1 / +1 / −1. At 50 mm the advantage disappears if either contributing setup is omitted. With both stresses the angle-only advantage came from three pairs on three setups with no displaced powers. No triple survived both stresses for the original, the angle change alone or the full learner. All timing medians were one. At 45 mm nominal, angle alone recovered pairs on 172603 and 172624. The full learner also recovered 172633. The latter gain followed the changed movement with either angle and either starting position.

**Decision.** The displaced wins contradict the hypothesis that only the execution of the correction causes losses. When learning to preserve lift over a timing range, test the delivered speed over a range of impact locations too. A movement relying on extra speed near the rim can fail after successful centering. The diagnostic rotation is unavailable as an action. No controller change follows.

### Checks and scope

The three bits select angle, position and movement in order. To isolate the first, rotate the simulated mount by the difference in resting pitch and displace the flex along the revised normal. The position source supplies the Ready pose and carried state. Recenter all five joint targets on that origin, clipping to the same absolute and relative limits. The original movement clipped on nine adjusted starts and the adjusted movement on ten original starts. These crossed position comparisons include changes in available travel. The angle-only comparison never clipped. Starts agreed. Hold from the earlier expiry in each matched comparison.

Using the gravity learner's angle alone reduced first drift to 42.4 mm/s and changed nominal powers from 35 to 34. The two reversed angles raised drift to 87.3 and 81.7 mm/s and reduced powers from 35 to 29 and 30. Each of these comparisons lost one original nominal power to the shared deadline before exchanging factors. Keep comparisons within the same pair.

All 120 original histories reproduced both scores at all 13 offsets under their own deadlines. Contact and lateral velocity errors were below 1.1e−13 in native units at nominal timing. In the additional check, center motion and the angular term summed to native normal speed within 1e−12 m/s. The extended plane is used only to diagnose the first failed crossing. Repeated commands with old camera histories cannot establish online adaptation, hardware performance or motion safety. All actors already practiced bouncing.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and Matplotlib. Start with generated archives absent.

```sh
.venv/bin/python -m scripts.continual.level_exchange
.venv/bin/python -m scripts.continual.level_exchange_speed
.venv/bin/python -m scripts.continual.level_exchange_plot
.venv/bin/python -m pytest -q tests/test_level_exchange.py
```

One numerical thread. Crossed grades used 8.27 CPU seconds including compilation, the extra speed check 2.93. Plot and tests together took about 2.4 CPU seconds. Allow 25 CPU seconds for this study including inspection and chart review.
