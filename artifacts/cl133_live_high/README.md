# CL133 · Preparing for high central shots in full native games

[Plan](PROTOCOL.md) · [Player](../../scripts/continual/live_high.py) · [Independent native reissue](../../scripts/continual/high_trace.py) · [Scorer](../../scripts/continual/live_high_score.py) · [Results](results.json)

**On the same 16 development starts, the prepared player gained ten legal returns, including five direct saves.** The gate was selected after inspecting historical CL126 and CL111 data. These are prior launches outside the CL079 demonstration bank. These results warranted testing fresh starts in [CL134](../cl134_high_transfer/README.md).

| Player | Total | Median | First playable | High earned | Shallow earned | Deep earned | Opponent replies |
|---|---:|---:|---:|---:|---:|---:|---:|
| TT2051 throughout | 22 | 1 | 15/16 | 2/13 | 3/17 | 4/5 | 22/22 |
| High motor | 26 | 1.5 | 15/16 | 5/14 | 6/20 | 5/6 | 26/26 |
| High with central preparation | 32 | 2 | 15/16 | 8/16 | 11/26 | 6/6 | 32/32 |

Both changes preserve TT2051 openings. Use the CL079 learned movement on earned replies with TT1730 estimated height above 1.04 m. The prepared version begins moving toward that stroke if the first incoming camera cue has predicted height above 1.10 m, lateral magnitude under .20 m and the projected trigger packet also predicts high. Refresh the goal until normal onset. Decide afresh which direct motor to use then. The player used only the public camera track and body signals. No online writes. The wrist image saved at launch has no effect on the player. The opponent and native physics are unchanged.

At the first differing command the high motor saved three compared with TT2051 and lost none. Preparation saved three vs high without preparation and lost none. These contrasts do not add, because the first divergence can occur on different shots. After a difference, subsequent deliveries depend on play. Launch 9208 lost one later return against TT2051. The best complete streak was five. Two unusable initial feeds paid nothing. Every game reached an arm failure.

Of 32 opponent replies to the prepared arm, 30 used first choice and two used index two. One arc lacked a shaping witness. Using successive bounce changes, the player returned 12/23 multiple changes and 8/15 spin changes. Reach certification on the stand remains open. This small sample cannot establish broad coverage or a population reply rate.

Reissued all 32 new native games independently. Checked 1,340 and 1,499 active movement commands plus 105 preparation commands on ten occasions. New game CPU seconds 93.64 and 106.00, replay 59.20 and 64.84. TT2051 baseline records reused from CL111. The inherited four-group field by_twist indexes launch groups here. All use the original untwisted 92 mm grip.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Completed groups are skipped
.venv/bin/python -m scripts.continual.live_high
.venv/bin/python -m scripts.continual.high_trace
.venv/bin/python -m scripts.continual.live_high_score
.venv/bin/python -m pytest -q tests/test_live_high.py
```
