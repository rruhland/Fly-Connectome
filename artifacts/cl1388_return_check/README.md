# CL1388 · Less residual movement, two lost hits on stronger surfaces

[Protocol](PROTOCOL.md) · [Setups](../../scripts/continual/return_check.py) · [Verification](../../scripts/continual/return_check_score.py) · [Results](results.json)

Repeat [CL1386](../cl1386_return_play/README.md) with four new development histories. Use constant restitution .555 and .70 per drop, swapping on drops 3–5. Change grip on 4–6. Vary release height, initial drift, spin, camera geometry and body. Both directions of change, with a drift and spin reversal for the grip change in two setups. Replay verifies every history. Carry and neutral first attempts were identical. Previous agreed through first differing issuance. Each history included a hold. No held starts, no sustained warnings and one missed activation on 138830 per player.

| 32 drops per player | Powered second | Also third | Total | First drops | Material changes | Other repeats | Last two per room |
|---|---|---|---|---|---|---|---|
| Previous CL1377 neutral | 20 | 8 | 28 | 4 | 8 | 16 | 7 |
| Learned recovery with neutral cue | 20 | 7 | 27 | 4 | 7 | 16 | 7 |
| Learned recovery with previous lesson | 20 | 6 | 26 | 4 | 6 | 16 | 7 |

Same twenty successful seconds. After initial contact count consecutive strikes with paddle speed above .05 m/s and rise at least 45 mm. No triple. The last column overlaps repeats. On the 16 weaker offers all three scored just five hits with no pair. Fourth contact and beyond remain unsolved. Both lost thirds occurred on a change from .555 to .70.

- On 138821 the previous controller achieved 55.9 mm. Both recovery variants narrowly failed, 44.9 mm with the remembered cue and 44.6 with neutral. Initial pitch offsets differed by a count vs previous.
- On 138833 the remembered response was .512 after the weak material. Carry and neutral started at the same pitch reference. Carry gave .042 m/s and 38.6 mm on the third vs neutral .118 and 47.9. Previous achieved .149 and 51.7. These are whole histories with independent updates.

Over 25.67 matched seconds, rapid measured reversals fell from 2.026/s to 1.286/s for carry. Shoulder .78 to .43, elbow .66 to .43, wrist .19 to .12, roll .39 to .31, pan zero. Command reversals fell from 5.03 to 2.69/s. Median measured speed fell from 17.99 to 16.69 degrees/s and jerk per speed rose from 573 to 586. Against neutral on 25.90 seconds, carry had more measured reversals, 1.27 vs 1.16/s. The movement result is mixed.

For 31 comparable activations per panel, the median whole-arm path in the 133 ms after the last active command was 1.273 degrees previous, 1.026 neutral, .878 carry. The median maximum single-axis excursion was .910, .679 and .569 degrees respectively. On the earlier CL1386 histories the paths were 1.335, .771 and .794 degrees. Carry worsened the path in four cases per panel. All median issued paths were zero. This measures remaining simulated motion and cannot certify a physical stop.

Keep the earlier comparison. Recovery repeatedly reduced movement after expiry, yet failed to preserve hits. Revisit timing from the current flight as a way to revise a stale expectation. Keep both losses as development regressions. Avoid promoting any memory advantage on one panel.

Run `python -m scripts.continual.native_batch return_check 0 1 2 3`, repeat with 4–7 and 8–11, then `python -m scripts.continual.return_check_score`. Use fresh audits when regenerating. CPU 611.12 seconds generation plus 189.34 verification excluding external processes.
