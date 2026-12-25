# CL1029 · Adapting to yesterday's delay can cost today's stroke

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/changing_clock.py) · [Controller](../../scripts/continual/changing_clock.cjs) · [Verification](../../scripts/continual/changing_clock_score.py) · [Results](results.json)

**The arm learned to track delay during play. It applied the change too late.** Across 44 later drops, mean absolute error improved in all four sessions. Both arms earned 28 active pairs. The adaptive arm had two fewer runs through contact four and three fewer active hits. Keep the existing default.

Both arms learn from flight outcomes. Each uses one 30 Hz external image stream during the existing 3.67 s startup movement for pose and time. The experimental arm learns the blade's response from its first drop and re-estimates the external camera age from ordinary play, keeping the previous age for movement under 5 mm. It can use a measurement only on the next attempt. The control holds startup timing. The wrist uses a fixed 50 ms estimate in both. Side latency changes in the renderer before detection, while wrist latency stays fixed per session. The true ages coincide at startup.

| Adaptive / startup | Offers | Timing MAE, ms | Active pairs | Through fourth | Active hits | Missed starts |
|---|---:|---:|---:|---:|---:|---:|
| First | 4 | 2.25 / 2.25 | 3 / 3 | 3 / 3 | 16 / 16 | 0 / 0 |
| First after a change | 12 | 16.42 / 9.75 | 5 / 6 | 3 / 5 | 23 / 28 | 2 / 2 |
| Other later | 32 | 4.28 / 10.69 | 23 / 22 | 15 / 15 | 82 / 80 | 6 / 6 |
| All later | 44 | 7.59 / 10.43 | 28 / 28 | 18 / 20 | 105 / 108 | 8 / 8 |

Gained pairs on 102919, 102929 and 102948. Lost 102937, 102944 and 102946. Later median longest active run two for both, 36 vs 33 hits in band. During 50.2 matched active seconds, 2.73 vs 2.67 rapid turns/s, 15.96 vs 15.60 turns/s and 701 vs 705 jerk/speed. Six vs four blade flags at preparation. No early writes or held activations across four held controls per condition. Independent replay checked movements, estimates and causal packet order.

These are fresh simulated drops and camera variations in the CL1012 family with passive first contact, supervisor requests and a two-second horizon. Neither a new physical family nor hardware. No claim of skill transfer from table play in this comparison.

Run `python -m scripts.continual.native_batch changing_clock 0 1 2 3` then `python -m scripts.continual.changing_clock_score`. 455.73 Python CPU seconds excluding Node and an initial setup error before any release.
