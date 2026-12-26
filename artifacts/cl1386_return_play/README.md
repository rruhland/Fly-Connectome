# CL1386 · Keep useful impacts and recover toward Ready

[Protocol](PROTOCOL.md) · [Setup](../../scripts/continual/return_play.py) · [Player](../../scripts/continual/return_play.cjs) · [Audit](../../scripts/continual/return_play_score.py) · [Results](results.json)

Test the [CL1385 motor](../cl1385_return_drive/README.md) with new camera feedback on each branch in the four [CL1377](../cl1377_rebound_play/README.md) development rooms. Slow restitution changes on drops 3–5, grip on 4–6. Carry uses the last usable slow rebound estimate from the side view and joint readings. Neutral uses .62 for that input. Both still learn about the arm and use the revised optical prediction. Early switches fully to recovery after eight commands. Previous uses the saved CL1377 neutral continuation including its fallback. First traces match through the first differing command. Carry and neutral have identical first drops.

Count consecutive impacts after contact one with paddle speed above .05 m/s and at least 45 mm rise. All 32 attempts count, including one missed activation per motor. No powered triples, starts during the four holds or sustained warnings. Independently replay cameras, motion, prior lessons and command arithmetic.

| Player | Powered second | Also third | Total | First four setups combined | Final commanded offset | Final measured offset |
|---|---|---|---|---|---|---|
| Previous | 28 | 12 | 40 | 5 | 9.33 | 14.17 |
| Carry | 28 | 12 | 40 | 5 | 3.00 | 8.28 |
| Neutral | 28 | 11 | 39 | 5 | 2.67 | 7.93 |
| Early | 28 | 0 | 28 | 4 | .67 | .65 |

Offsets are median mean absolute displacement over three pitch joints, in counts at the final active sample relative to the Ready reference for commands and initial measurement for motion. Carry retained every previous win. On 28.70 matched seconds, rapid measured reversals fell from 3.275 to 2.230/s, median speed from 18.12 to 17.09 degrees/s and jerk per speed from 609 to 584. Travel fell from 14.55 to 12.84 degrees/s. Count a rapid reversal when two successive reversals on one axis occur within 100 ms, excluding velocity magnitudes at or below 3 degrees/s. Neutral also gave 2.230/s against carry. Early gave .371/s at 15.03 degrees/s on its shorter paired windows and lost all pairs.

On drop 137706, carry raised the third contact 48.4 mm vs 43.1 for neutral. The prior was .627 vs .62 and starting offsets had also diverged by one count. This single gain on material restoration cannot establish a direct benefit of the previous lesson at equal pose. See [fresh histories and motion after expiry](../cl1388_return_check/README.md). Simulation only.

Run `python -m scripts.continual.return_play policy`, then `python -m scripts.continual.native_batch return_play 0 1 2 3`, repeating for 4–7 and 8–11. Run `python -m scripts.continual.return_play_score` with fresh audits after any generation change. CPU 553.65 seconds generation plus 184.98 verification excluding external processes.
