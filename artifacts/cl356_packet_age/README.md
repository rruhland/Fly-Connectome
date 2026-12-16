# CL356 · Learning from delayed camera packets transferred poorly to the wrist

[Protocol](PROTOCOL.md) · [Online observer](../../scripts/continual/packet_age.py) · [Scores](results.json) · [Timing tests](../../tests/test_packet_age.py) · [Post hoc analysis](turns.json)

Replay the public camera outputs from 24 CL349 center games in order. Restore that experience independently at each CL317 wrist-only drop. In separate streams, delay every packet by one or three 60 Hz ticks. Predict the position the camera would report now. When a measurement arrives, pair it with the prediction issued for its acquisition tick and update the next prediction. Reset the temporal buffer at point boundaries. No future packets, contact labels or skill indicator are supplied to the model. The target includes the camera's own estimation error.

The same discounted least squares correction acts on a gravity and quadratic drag estimate. It sees velocity, change in velocity, inconsistencies between measured displacement and velocity, height and packet availability. Each error has positive weight, decreasing smoothly for large surprises. Table learning starts empty, so cold and carry coincide there. The initial table fit is zero, equivalent to the drag predictor. The wrist-only comparisons start from a copy of the table memory, that memory frozen and an empty model. Every role sees identical measurements.

| Age | Sample | Valid pairs | Live / median | Cold / median | Frozen / median | Drag / median |
|---|---|---:|---:|---:|---:|---:|
| 1 | Final 12 table games | 2,867 | 8.36 / .90 | 8.36 / .90 | 8.15 / .10 | 8.15 / .10 |
| 1 | Wrist first 20 each | 80 | 4.69 / 1.91 | 4.16 / 1.11 | 4.73 / 2.01 | 4.43 / 1.61 |
| 1 | Wrist all | 923 | 4.00 / 1.51 | 3.64 / 1.01 | 4.52 / 2.01 | 4.20 / 1.57 |
| 3 | Final 12 table games | 2,762 | 25.94 / 5.96 | 25.94 / 5.96 | 33.96 / 3.84 | 33.96 / 3.84 |
| 3 | Wrist first 20 each | 80 | 26.22 / 12.09 | 20.45 / 3.52 | 26.62 / 13.45 | 20.97 / 4.78 |
| 3 | Wrist all | 911 | 21.71 / 9.29 | 18.93 / 4.84 | 24.99 / 11.99 | 20.15 / 4.95 |

Values are mean / median Euclidean position errors in mm. All comparisons including stale position, linear motion, gravity and the running bias are in the scores. At age three the first 12 wrist estimates before any wrist writes averaged 12.11 mm carried vs 4.09 cold. In the six ticks before each hit the final 12 table games averaged 10.20 vs 22.10 mm drag across 162 pairs. Wrist pre-hit error averaged 10.89 vs 6.26 cold and 4.51 drag on 268 pairs. At age one these table and wrist pre-hit means were 4.14 vs 3.97 drag and 1.72 vs 1.17 cold and 1.62 drag. No wrist release beat the best simple control on its first 20 valid estimates at either age.

Across 8,404 table ticks, age one excluded 24 for latency and 927 for invalid packets, age three excluded 72 and 1,147. Across 960 wrist ticks, corresponding counts were 4 and 33, then 12 and 37. Scores include the breakdown by invalid origin, target or both. The combined prediction and learning call for the comparison suite took 1.44 and 2.01 ms at p99, excluding sensor processing and actions. These delays were imposed on recorded streams. Rendering throughput and actual hardware latency remain untested here.

**Post hoc finding.** [Split](../../scripts/continual/packet_turns.py) the three-tick pairs by whether the observed velocity change after gravity compensation exceeded .75 m/s. This uses the target for diagnosis only. It can include camera errors and real impacts. On 395 large changes the late table mean fell from 200.42 mm drag to 115.24 learned. On the other 2,367 it rose from 6.18 to 11.04. On the first wrist estimates the carried learner beat cold on 15 large changes (75.94 vs 93.48), but lost on the other 65 (14.75 vs 3.60). Fitting a single correction to both kinds of motion carries a substantial cost between impacts.

**Stop this forecast family.** It failed the transfer criterion. No actions changed. Run `python -m scripts.continual.packet_age` and `python -m scripts.continual.packet_turns` under CL161 settings in a scratch checkout. Primary run 4.63 worker CPU seconds, excluding review and the post hoc split.
