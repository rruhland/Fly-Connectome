# The timing gain shrank on separate games

**Stop the fixed delay.** Replicate TT732 unchanged on the 24 TT731 ordinary-drive games. The original scores had been partially seen, with no prior screening for timing opportunities. Six games triggered. At the first change in each game the incoming ball and issued prefix were verified identical. The modified drive rescued one failure, left two failures unresolved and retained all three other legal shots. Nine changes in all earned five legal returns. Later actions could face different incoming balls.

| TT595 closing roster | Median | Total | Immediate failures | Best | Opponent answers |
|---|---:|---:|---:|---:|---:|
| TT731 ordinary drive | 8 | 221 | 4 | 33 | 220 |
| Same drive with delayed optical clock | 7.5 | 220 | 4 | 44 | 218 |

One streak improved, two shortened, 21 tied. On [start 8](drive-08.json.gz) a rescue extended 18 to 44. Native [command replay](witness-08.json.gz) verified 39 returns, an opponent miss, a serve with the count still at 39, then five more returns through the final arm failure. All 4,393 controls reproduced. Zero penetrations in 35,133 samples, minimum clearance 13.2 mm. This is a fixed historical controller.

On [start 22](drive-22.json.gz) the score fell from [30](../tt731_opening_course/drive-22.json.gz) to 4. Both first returns were legal. The opening modification moved the next incoming bounce from (0.102, −0.705) to (−0.045, −0.419) m. The arm lost on the fifth attempted return with fixture contact. The differing subsequent trajectories preclude crediting the opening change with a known expected loss of 26.

Reused 19 native points after TT709 recomputed all drives and confirmed zero timing changes. Reran altered points from launch and every continuation thereafter. The report checks both drive calculations and all 3,603 intervention and hold ticks. The inherited `changed` field describes the original TT708 decision only. Use the report's explicit waits for intervention counts. The run used 115.3 new worker CPU seconds and verification another 52.4. The generic point totals include inherited time.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt733_clock_games.py) · [Audit](../../scripts/experimental/tt733_report.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt733_clock_games "$i" & done
wait
python -m scripts.experimental.tt733_report
python -m scripts.experimental.tt733_witness
```
