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
