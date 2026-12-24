# CL817 · Better blade estimates bought one more pair

[Protocol](PROTOCOL.md) · [Update](../../scripts/continual/tool_update.cjs) · [Continuing simulation](../../scripts/continual/tool_update.py) · [Same commands](replay.json) · [Replay and scoring](../../scripts/continual/tool_update_score.py) · [Results](results.json) · [Tests](../../tests/test_tool_update.py)

**The first drop taught the learner how the blade appeared to move. Conditioning the action on this lesson failed the registered performance criteria.** On [CL814](../cl814_second_drop/README.md)'s unchanged carry commands, mean absolute displacement error fell from 2.54 mm to .80 mm, improving 23 of 24 releases. Shifting the association by four reads raised error to 4.91 mm. The one regression was 81422, a missed activation with five eligible marks. These are apparent millimeters using the side camera, a 76 mm nominal radius and .05 s assumed age. Flex, sensing delay, scale, pitch and errors in nominal geometry can all influence this fit.

For each preceding offer use five received face marks to estimate center and scale. Regress the later visual residual relative to nominal displacement on eight successive changes in encoder height. Preserve the four [CL758](../cl758_table_tool/README.md) table filters as separate ridge priors of precision 36. Each fit uses only the original offer. Carry joint statistics separately through the supervised return and keep learning those during the second offer. In the broken control shift the regressors alone by four reads. For the fixed-command comparison evaluate the mean filter at the available marks with nonzero encoder history on the original follow-up. Average within each drop before averaging drops.

| 24 follow-ups | Active seconds | Active pairs | Through fourth | Active / 140–180 mm | End near Ready | Measured jerk per speed, s⁻² | Reversals per moving second | Post-expiry travel, ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Carry | 22 | 10 | 3 | 38 / 8 | 8 | 697 | 15.88 | 1.35 |
| Updated | 23 | 11 | 3 | 40 / 8 | 5 | 680 | 15.37 | 1.51 |
| Shifted | 15 | 5 | 4 | 27 / 5 | 12 | 734 | 15.48 | 1.12 |

One net new pair on 81421. Through fourth gained 81406 and lost 81417. The reset and return-only baselines already achieved five through fourth. Both new methods changed actions on all 23 activations, missed 81422, had no early permission and remained at the Ready reference for all four wait controls. One flight still open per condition at two seconds. These are selected continuations from familiar equipment after a supervised return. This does not address first-time self-calibration or the false starts in [CL816](../cl816_release_identity/README.md).

About 197.02 Python CPU seconds for generation, replay, scoring and the additional fixed-command comparison excluding Node. Use CL814 inputs and environment.

```sh
python -m scripts.continual.tool_update
python -m scripts.continual.tool_update_score
python -m scripts.continual.tool_update_replay
python -m pytest -q tests/test_tool_update.py
```
