# CL1774 · Stronger powered lifts on 24 fresh arms

**The new controller earned 36 powered lifts against 32, with no displaced awards at 45 mm.** It earned 33 with online arm learning frozen. The gains occurred on three lively releases. On the weaker ball, performance was flat and some timing and motion measures worsened. The [follow-up](../cl1776_landing_exchange/README.md) found **no change to the number of consecutive 45 mm rises on any release**. Keep the new motor as a replication candidate for powered movement. Sustained bouncing remains open.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/landing_play.py) · [Direct motor](../../scripts/continual/landing_play.cjs) · [Verification](../../scripts/continual/landing_play_score.py) · [Summary](../../scripts/continual/landing_play_summary.py) · [Results](results.json) · [Tests](../../tests/test_landing_play.py) · [Hashes](files.sha256)

![Paddle speed changed three outcomes](../cl1776_landing_exchange/contacts.svg)

## What transferred?

Freeze [CL1772](../cl1772_landing_gain/README.md)'s score-only weights. Use the same ordinary wrist preparation and a response prior from earlier table training updated on the 60 Ready readings. The weights change direct joint rates as the public flight forecast evolves. They take the starting pose, projected side movement, current estimate of joint response and preceding issued rate as inputs. Active updates the estimated joint response from each measured increment, frozen holds its Ready estimate, erase omits only the projected side coordinate. Prior is the unmodified controller with the same Ready and active learning. Both motors had prior bouncing practice. Each arm receives a first attempt, with no earlier attempts on that particular installation. This tests adaptation within a drop. It cannot demonstrate recall after a restart or acquisition from table play alone.

Each player receives its own rendered feedback and actuator history. Pair starts and check the same 60 preparatory readings and initial estimate. Generate one attempt per variant on all 24 arms with four delivery schedules, varied releases, grip, tilt, camera and actuator response. Later setups include ringing and a mixture of fast and slow axes. Verify all issued pitch rates against the observed state, body readout, encoder updates, limits, nominal impacts and shifted mechanical replays. The 96 attempts are 24 paired comparisons. Four additional active-player holds never started.

## What changed in play?

Count successive powers starting at physical contact two, strictly before expiry, requiring upward paddle speed above 50 mm/s and rise at least 45 or 50 mm. Minima sum each attempt's minimum count over 13 timing shifts within ±10 ms holding commands fixed. Median and reach use 45 mm.

| Controller | Powers 45 / 50 | Minima | Reached 1 / 2 / 3 | Median | Rapid turns issued / measured |
|---|---:|---:|---:|---:|---:|
| Prior | 32 / 31 | 31 / 31 | 19 / 10 / 3 | 1 | 19 / 19 |
| Active | 36 / 35 | 33 / 31 | 20 / 12 / 4 | 1.5 | 15 / 17 |
| Erase | 34 / 33 | 33 / 31 | 19 / 11 / 4 | 1 | 17 / 15 |
| Frozen | 33 / 31 | 32 / 30 | 19 / 11 / 3 | 1 | 17 / 18 |

No fourth or eighth power. No 45 mm loss, two extra powers after removing the best attempt. The replication gate for active passed. Erase also passed as a simpler comparison. The extra opening on 177404 depended on both current response updates and side evidence. It disappeared at six of 13 timing offsets. On 177406 all new versions gained a second lift. On 177408 both active versions gained a third. The [crossed analysis](../cl1776_landing_exchange/README.md) shows which grades survived changing the visual history.

Full five-axis rapid turn counts above use the active duration of each player. Matched windows excluded 177402 and 177405. Measured speed went from 19.25 to 19.15°/s and jerk per speed from 474 to 480 s⁻². The reported peak simulated travel after expiry remained 3.62°. Fewer rapid turns alone do not imply smoother or safer real motion. For the 12 weaker setups (.62), both original and active reached 13 / 12 powers. The higher minimum fell from 12 to 10, measured rapid turns rose from five to nine. For the 12 lively setups (.78), active earned 23 / 23 vs 19 / 19 with minimum 21 / 21 vs 19 / 19 and eight measured turns vs 14. Keep the weaker challenge given the [prior Desk analysis](../cl1522_desk_energy/README.md).

770.32 CPU seconds including generation and reissue of the retained files. An initial packaging mismatch between a Python dictionary and the simulation adapter stopped generation before any changed action. Two reference histories were generated again with the corrected adapter. The roster, weights and comparisons stayed fixed. The odd and even generators can run concurrently in separate processes.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.landing_play 0 28 2
.venv/bin/python -m scripts.continual.landing_play 1 28 2
for i in 0 4 8 12 16 20 24; do
    .venv/bin/python -m scripts.continual.landing_play_score "$i" "$((i+4))"
done
.venv/bin/python -m scripts.continual.landing_play_summary
.venv/bin/python -m pytest -q tests/test_landing_play.py
```
