# CL1786 · The price of one missing side-camera mark

**Four failed drops on one simulated setup became four two-lift streaks when one detected ball mark was allowed through.** Across 24 releases the bounce median went from one to two. The changed movements also produced more abrupt turns. This identifies an opportunity for an independent sensor. The real camera may never have captured the missing mark.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/gap_cost.py) · [Results](results.json.gz) · [Tests](../../tests/test_gap_cost.py) · [Hashes](files.sha256) · [Checks](../../scripts/continual/gap_cost_score.py) · [Chart](../../scripts/continual/gap_cost_plot.py)

![One extra measured ball reading at 233 ms permits a continuous shoulder response after 300 ms.](reading.svg)

## Intervention and evidence

In [CL1784](../cl1784_travel_play/README.md) the testing environment removed the ball detection at the first side-camera exposure stamped at or after 200 ms in 12 of 24 drops. Repeat all 12 with that omission disabled. Keep natural detector losses, camera processing, sensor ages, motion limits, Ready and expiry. Verify the identical history before the intervention, original detector output at the changed stamp, all subsequent commands, body response and physical contacts. Include the other 12 unchanged. These are paired development attempts with the ordinary feedback controller.

| All 24 | Powers / minimum over 13 timing shifts | 50 mm powers / minimum | 45 mm rises | Reach one / two / three powers | Two optical estimates | Rapid measured turns |
|---|---|---|---:|---|---:|---:|
| With omission | 31 / 30 | 29 / 29 | 31 | 18 / 10 / 3 | 17 | 11 |
| With detected mark | 40 / 39 | 36 / 33 | 41 | 22 / 15 / 3 | 21 | 29 |

- **178405–08** had the mark, a natural miss, then another detection. At the first changed read the issued action was identical. Two reads later the original player stopped. Restoring the mark let the controller use the next observation, move through the hit and earn two powers on all four attempts. They also added 15 rapid measured turns. Only three of the eight extra powers survived every timing shift at 50 mm.
- **178413–16 and 178421–22** had no natural miss in this window. On 178413 delivering the first mark changed the timing and gained a second lift with three more rapid turns. The others tied in powers.
- **178423–24** still lacked both subsequent detections. The extra observation added a decision but left the issued movements and zero scores unchanged.

Eight of nine additional powers came from the same installation. Dropping that setup leaves one additional power. Keep the automatic stop. Evaluate whether an independent live wrist reading can provide trustworthy evidence before the gap, with false detections, moving views and held controls. The [rate comparison](../cl1787_intact_play/README.md) tests the motion cost. Used 93.58 CPU seconds for simulation and verification.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
for i in 4 12 20
do
  .venv/bin/python -m scripts.continual.gap_cost "$i"
done
.venv/bin/python -m scripts.continual.gap_cost_score
.venv/bin/python -m scripts.continual.gap_cost_plot
.venv/bin/python -m pytest -q tests/test_gap_cost.py
```
