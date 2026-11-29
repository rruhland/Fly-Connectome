# A single optical state with horizontal and vertical components from different trackers

TT75's existing forward-only observer improved its first independent eight points even though a replay with identical issued motions showed a vertical blind spot. The denser RGB estimate greatly reduced horizontal reception error but increased vertical error. TT141 asks whether the independent planner can use its better horizontal state while retaining the original camera's height and vertical speed. It does not replace the old optical features used by any learned motor field, temporal prior, retrieved fragment, or reward archive. The measuring setup, original centered SO-101 geometry, and actual continuous randomized near/far referee are unchanged. [TT75 component attribution](../tt75/forward-only/attribution.md) · [TT134 vertical motion qualification](../tt134_teacher_state/README.md)

## The shared decision clock

Both camera estimates are evaluated at the current public 60 Hz control timestamp. The original 30 Hz tracker supplies the current vertical position and vertical velocity. The receiving-only 120 Hz crop estimate supplies lateral and longitudinal positions and velocities. The snapshot retains the existing original bounce flag and angular belief (zero with this original optics checkpoint). It is exposed only inside `engine.observe`. An attempted future read of the fused snapshot raises an error rather than pretending a flight model runs inside the tracker. Native propagation starts from that one current state.

Fusion requires two finite, reasonably compatible inbound states. A near-surface fall or disagreement about a nearby descent-to-rise is treated as ambiguous. Missing, inconsistent or non-inbound states pass the original tracker through verbatim. No live physics state, opponent request, impact announcement, future frame, test ID, or prior score is a controller input. The adjudicated bounce is available only to the separate recorded-action analysis selection and never to deployable fusion. [Causal fusion and fallback](../../scripts/experimental/tt141_optical_fusion.py)

A second candidate estimates the correlation of old and dense errors separately by axis. It forecasts a later RGB center with the same small ballistic propagator for both trackers. It can update only after that later center has arrived, and ignores labels whose observed short flight includes a low surface passage, reversal or gap. The constrained scalar covariance solution ties the position and velocity weights on each axis and is shrunk toward the fixed mix. The ball remains unmarked. No training uses native ball labels or backpropagation.

## Preplay check with unchanged issued actions

| Independent nominal initial state | x MAE | y MAE | z MAE |
| --- | ---: | ---: | ---: |
| Original p/v and zero spin | 2.32 mm | 7.37 mm | 7.38 mm |
| Full dense p/v and spin | 0.72 mm | 2.63 mm | 14.13 mm |
| Fixed horizontal fusion, original z/vz and spin | 0.69 mm | 2.16 mm | 7.43 mm |
| Causal adaptive axis fusion | 0.71 mm | 2.25 mm | 9.21 mm |

The comparison holds all actual encoder/reference histories, future signed actions and the native forward equations fixed. All 27 common reception labels from eight previous releases were eligible for the joint state. Fixed fusion reduced mean horizontal absolute error by 70.6% and increased vertical MAE by only 0.047 mm. The adaptive candidate improved the same horizontal metric by 69.5% but exceeded the predeclared +1 mm vertical limit. The adaptive arm was **not** played. These are comparisons to later RGB samples on earlier recordings, not new physical returns or evidence of a general timing improvement. [Frozen gates and assigned releases](protocol.json) · [Complete 61-window optical check](same-action-optics.json)

## New normal games

Six outside release IDs were randomly sampled from the fixed measured opening pool without looking at any receiving or opening score. They are disjoint from TT80, the old TT75 comparison and carry/field/reception-school sources. Every arm starts from the same frozen bank. The whole-game assignment compares stock, the full TT75 forward-only observer and the fixed mix. No first game is dropped or relabelled. The original first32 and the ongoing independent TT75 extension remain unchanged. [Whole-game protocol](protocol.json)

The fixed hybrid returned 21 balls against 54 for stock, with one win, two losses, and three ties on the six paired releases. Both modes converted five of six first offers. On all five changed games, both modes paid the exact same first incoming ball from an identical physical prefix. Their changed outgoing strokes exposed them to different realized replies. The sixth point retained identical commands and events. This is failure to improve whole rallies, not evidence that the fixed hybrid failed to return the mechanically identical first balls.

On 11791 the score dropped from 41 to 2. The changed first stroke sent the ball laterally at +0.638 m/s versus +0.195 m/s under stock. The same next opponent draw sent a reply that crossed the receive line 23.4 mm higher, and both arms returned it. The third realized offer reached the fixed player 0.78 m/s faster than the stock branch at that receive line. The fixed player contacted it but sent it into its own half. On 6401 the fixed hybrid lengthened a different physical continuation from 2 to 10, also without changing the first identical incoming result. [Paired motions and referee receipts](whole-report.json)

| Release | Stock | Fixed horizontal fusion | Full dense |
| --- | ---: | ---: | ---: |
| 11791 | 41 | 2 | 11 |
| 7544 | 1 | 1 | 12 |
| 6401 | 2 | 10 | 15 |
| 3234 | 3 | 3 | 1 |
| 8772 | 7 | 5 | 15 |
| 15777 | 0 | 0 | 0 |
| **Total** | **54** | **21** | **54** |

Full dense won three points against stock, lost two and tied one. It peaked at 15, versus 41 for stock. All three modes returned the same five first offers. Stock and full dense both made 49 later legal returns from 54 later legal deliveries overall, but the individual replies differed because the earlier strikes differed. The fixed hybrid made 16 of 21 later returns. No optical variant is promoted from this block. The result isolates the limits of a more accurate state estimate as a replacement for the whole existing forward search. It does not rule out using that state as a second check on an already proposed motion, or negate earlier evidence on the separately assigned TT75 streams. Across this block, stock, fixed and full dense used about 157, 177 and 401 CPU seconds respectively. The points differed in duration, and 120 Hz is a simulation exposure clock, not a wall-time control rate. [All stock games](stock.json.gz) · [All fixed games](fixed.json.gz) · [All full-dense games](dense.json.gz) · [Exact matched analysis](whole-report.json)

Independent command-only replay reproduced the exact event, request, and score histories for each mode’s best point. All 53,195 native solver samples passed the original CAD clearance check. The stock peak used 32,015 samples, fixed fusion 8,521 and full dense 12,659. Each replay verified that the rulebook hit came from solver contact on the assigned physical paddle. [Native replay evidence](native-verification.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt141_optical_play optical
python -m scripts.experimental.tt141_optical_play stock
python -m scripts.experimental.tt141_optical_play fixed
python -m scripts.experimental.tt141_optical_play dense
python -m scripts.experimental.tt141_optical_report
python -m scripts.experimental.tt141_optical_report --replay
python -m pytest -q tests/test_tt141_optical_fusion.py tests/test_tt75_forward_install.py
```
