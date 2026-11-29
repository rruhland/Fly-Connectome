# Reset the inbound fit at the observed far-racket reversal

TT121 found that ordinary stereo's first signed inbound estimate
had median native velocity-vector error 2.72 m/s. The first two
compatible, fresh fits reduced it to 0.29 m/s. The body had already
settled from its previous stroke before the far hit and began its
next movement before obtaining that second reliable fit. TT126
tests whether the existing 30 Hz stereo views already contain
earlier reliable velocity information. It does not change camera
geometry, exposure frequency, robot joints, referee, or opponent.
[Earlier optical timing and actual encoders](../tt121_recovery_memory/README.md)

The learner compares a smooth outgoing flight to two continuous
position arcs meeting at an unknown change time. It considers
candidate changes inside recent exposure intervals and accepts
one only if the two-arc fit is decisively better, plausible signed
velocities reverse and the post-reversal estimate does not depend
too strongly on which observed interval contained the change.
The pre- and post-flight acceleration priors use the same simple
drag and gravity form. A second family uses two causal raw
displacements. No actual racket contact clock, simulator truth,
new image stream, opponent request, or later RGB is given to
the deployed estimate. A separate diagnostic knows the physical
separation time but must still fit velocity from observed post-hit
centers. It is a comparison, not a controller.

The frozen roster captures 24 whole release IDs on published native
physical tapes, up to four ordinary far hits per point. Seven development
releases choose a filter by time to reliable estimates without extra
false starts, and 17 are held. Reliable means ≤0.5 m/s velocity-vector error
and ≤25 mm position error within 200 ms after the actual far hit,
compared only by the evaluator. False starts and duplicate activations
are counted across all captured exposures. A late stable stock fit
takes over unchanged. This is far-racket segmentation, not the
later near-table high-frame-rate work in TT75.
[Frozen capture and error budgets](protocol.json)

Before touching held labels the development set yielded 25 far
offers. The two-arc detector reduced median time to a reliable
sample from 127.08 ms to 60.42 ms. Nineteen of 25 fit the error
budget by 67 ms, versus none with stock. Its activation itself
was within budget on 22 of 25 cases. Neither detector falsely
started a new physical inbound episode here.
[Development rule and parameters](detector.json)

If the held optical improvement persists, the unchanged learned
direct-joint field is queried on uniquely earlier verified camera
inputs and actual encoders. This diagnostic does not issue
controls. Only if its support and the optical clock pass a gate
do six additional independent normal points compare early optics
against unchanged optics on one identical frozen motor bank.

## Held sensing result

All 24 archived native controls replayed exactly. The 17 held releases
contained 45 far contacts with enough time for an audit. The median first
reliable estimate came at 58.3 ms with early segmentation followed by
the unchanged normal fit, versus 127.1 ms with standard optics alone.

| Reliable by time since the physical far hit | Standard | Segmented then standard | Exact-clock diagnostic |
|---|---:|---:|---:|
| 50 ms | 0/45 | 10/45 | 12/45 |
| 67 ms | 0/45 | 34/45 | 38/45 |
| 83 ms | 0/45 | 36/45 | 42/45 |
| 100 ms | 0/45 | 39/45 | 44/45 |
| 167 ms | 45/45 | 45/45 | 45/45 |

The standalone detector admitted 42 arcs. It was already within the
fixed error budget on 39 admissions. It did not falsely start on
another physical phase or start the same episode twice. The standard
first signed read was within budget on only 1 of its 46 admissions
and announced one duplicate. These results concern camera timing,
not improved returns in a game.

The cached threshold sweep matched direct calls to the standalone
online detector on all 3,781 held control frames.

[Exact raw-camera clock and evaluator samples](clock.json.gz) · [Full held estimates and error-budget counts](comparison.json) · [Independent ordinary game assignments](games.protocol.json)

## Can the existing motor field act on the new estimate?

Thirty-nine of the 45 held far offers had an audited reliable interval
available to the causal fit but not yet to the ordinary fit. In 38 of
those 39 offers, the unchanged learned motor field requested a new
target more than 20 mrad from the attained reference on at least one of
the first five joints. The field used only the new optical reading and
the replayed encoders. No candidate control was issued in this audit.

[Exact encoder inputs, prior references, and requested target deltas](motor-support.json)

## Six independent opponent streams in actual play

The qualifying sensor change advanced the fit supplied to the same
unmodified learned actor. Each preassigned stream was run twice with
identical initial memory, and no learning was allowed between the paired
games. The centered plant, existing RGB cadence, direct motor limits,
physical referee, and powered continuous opponent were unchanged.

| Release | Standard paid returns | Earlier optics paid returns |
|---|---:|---:|
| 8056 | 1 | 13 |
| 11545 | 3 | 1 |
| 5885 | 5 | 5 |
| 6928 | 15 | 1 |
| 9129 | 3 | 20 |
| 11171 | 8 | 8 |
| All six | **35** | **48** |
| Five without inherited practice on the same release | **32** | **28** |

Commands changed in all six pairs. Both arms scored on all six
physically matched first deliveries. The subsequent physically delivered
balls differed even though the requested random draws were identical,
so none of the paired total differences is a matched receive rescue.
The large aggregate gain comes from a previously practiced measured release
with a new powered opponent stream and does not hold without it. Keep the
sensor timing result, but do not replace the ordinary actor's optical
input on this evidence.

[Frozen game roster](games.protocol.json) · [Summary](game-summary.json) · [All issued commands and native referee events](games.json.gz)

The two largest opposite swings trace back to different outgoing
strokes on the same first arrival, not to a change in whether it scored.

- On 6928 (15→1), movement starts 33 ms sooner. The first outgoing
  separation changes velocity from (−.061, 4.369, 2.353) to
  (.235, 3.957, 2.101) m/s. Its far bounce moves 29 cm nearer the net.
  Under the same next requested draw, the new reply crosses the receive
  line 32 mm lower and hits the blade 98 mm lower. The resulting graze
  leaves the blade moving toward the learner at 1.276 m/s, then hits the
  fixture. Both first strokes paid. The old second offer paid, but the
  different new second offer did not.
- On 9129 (3→20), the earlier estimate actually delays the first motor
  step by 17 ms. The first blade contact shifts from 6.4 to 20.0 mm
  from its center, and the far bounce moves 16.8 cm sideways. Both arms
  pay on the first three offers. The different fourth reply crosses
  the receive line at 0.951 m under standard sensing versus 1.014 m
  under earlier sensing. The former goes into the net and lands on
  the learner half, while the latter pays. This is not a repaired
  same-ball miss.

[Original command entries, physical positions, takeoff velocities, and actual following replies](outgoing-trace.json)

## A centered low whose movement must start earlier

On two previously archived actual answered tapes of centered low 9254,
the corrected command first differs from the ordinary command at tick
40. Both event streams replayed exactly. Tick 39 has no exposure after
the far-racket separation, and tick 40 has only one. The frozen detector
did not admit either input. Its first admission was at tick 42 with a
velocity error of 0.677 m/s, above the 0.5 m/s held budget. This was a
separate diagnostic after the held sensing test. The median improvement
elsewhere does not make this particular earlier stroke available.

[Both exact source clocks](9254-source-clock.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt126_reversal_capture plan
python -m scripts.experimental.tt126_reversal_capture run
python -m scripts.experimental.tt126_far_reversal fit
python -m scripts.experimental.tt126_far_reversal held
python -m scripts.experimental.tt126_motor_support
python -m scripts.experimental.tt126_reversal_play plan
python -m scripts.experimental.tt126_reversal_play run
python -m scripts.experimental.tt126_game_report
python -m scripts.experimental.tt126_outgoing_trace
python -m scripts.experimental.tt126_source_timing
python -m pytest -q tests/test_tt126_far_reversal.py
```
