# Body 10 · Filtered PAN with varied encoder glitches

[Design](PROTOCOL.md) · [Standard](standard.json) · [Loaded](loaded.json)
· [Mixed](mixed.json) · [Test driver](../../../scripts/bouncing/fault_repeat.py)

A single suspect encoder falls back to the last position for that axis.
The inverse excludes its affected examples, preserving other axes.
The loaded and mixed panels add 0.04° standard deviation noise and
signed 1.5–3.8° spikes on any joint every 9–19 exchanges. Mixed also
uses the [Body 08](../body08/README.md) drive disturbance, reduced torque,
changed ball physics and a rotated table camera. Clean PAN has the same
camera and body as each row without the injected disturbances.

| Controller | Standard | Loaded | Mixed | Total | First 1.5 s | 12–20 cm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean PAN | 52 | 40 | 43 | 135 | 46 | 88 |
| PAN | 52 | 25 | 32 | 109 | 45 | 68 |
| Filtered | 52 | 32 | 44 | 128 | 48 | 73 |
| Filtered frozen | 53 | 41 | 43 | 137 | 48 | 85 |
| Filtered cold | 21 | 20 | 16 | 57 | 46 | 18 |

All four clean sequences of issued targets matched exactly. Among 58
changed measurements, mean absolute error went from 2.62° to 0.11°
with no regressions. Filtered PAN gained 19 rises, 13 excluding the
largest change. It lost one on 14501. It beat cold by 40 on disturbed
trials but lost eight to freezing there, including an eight-rise loss
on 14501. The separate test of height control failed. The increase
of five in-band rises became a loss of one excluding 14604. On the
loaded panel alone the filter dropped from 17 in-band rises to 11.
Keep the experiment accessible through a simulated demo. Existing PAN
choices remain unchanged.

Run `python -m scripts.bouncing.fault_repeat` in the
[practice environment](../vision09/README.md). Separately run
`python -m scripts.bouncing.practice --demo-feedback` for one
development run with 13 replaced readings, a camera turn and weak
actuation. Replay reproduced 195 acknowledged commands, 129 optical
observations and all 13 substitutions. Changing a saved estimate by
0.01 rad caused replay to reject the log. The original raw encoder
values remain separate from the estimates. Hardware validation is open.
