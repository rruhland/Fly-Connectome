# CL785 · A policy updated from delayed tracking errors fell behind the unchanged motor

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/retrospective.cjs) · [Runner](../../scripts/continual/retrospective.py) · [Audit](../../scripts/continual/retrospective_score.py) · [Results](results.json)

**Reject the update.** Changes to measured motion preceded the third contact on all 16 later drops. Through fourth, carry gained two and displaced three vs unchanged and lost two without gains vs shifted credit. The arm moved with fewer reversals, yet ran farther after the movement permission expired.

| Variant | Initial 8 through fourth | Later 16 pairs / through fourth | Later active / in band | Zero active | Ready at end | Reversals/s | Jerk/speed s⁻² | Travel after expiry ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unchanged | 3 | 11 / 7 | 41 / 7 | 1 | 6 | 16.47 | 727 | .84 |
| Carry | 3 | 10 / 6 | 37 / 7 | 2 | 4 | 14.85 | 662 | 1.37 |
| Shift credit | 3 | 10 / 8 | 38 / 3 | 2 | 4 | 15.01 | 721 | 1.29 |

After the initial column all numbers refer to offers three through six in each stream. Carry left four flights open at two seconds, four edge losses and eight settled. Unchanged had five open, four edge and seven settled. On all 24 releases, unchanged, carry and shifted achieved 10, 9 and 11 through fourth. Each had a maximum of five consecutive active hits. Every offered release activated with no premature motion. All four hand-held descents in each arm remained unauthorized with no writes or updates. This is a small negative panel.

## Learning rule

An independent review suggested [retrospective cost adaptive control](https://github.com/mohseninima/RCAC_cpp/blob/3ec2fa47db2a68352fb0ae61d035685dd1f89674/RCAC.cpp#L62-L166). The example uses a known impulse response. Here ordinary simulated table movements supply the [CL770](../cl770_response_population/README.md) encoder and [CL758](../cl758_table_tool/README.md) surface estimates. No code from that implementation is needed. For each joint, features include the requested time, pitch and speed, pending speed, previous reference, previous increment and bounded CL761 proposal. Learn a matrix producing a residual of at most two encoder counts on the current increment. Apply the original travel and rate limits. Save the actual delivered difference relative to the bounded base.

At the latest requested time for each forecast, wait for quantized reads bracketing the position and velocity estimates. Use inferred pitch and surface speed from encoders and the average learned surface filter. The actor never receives actual impact time, tool identity, blade measurements from the evaluator or future data. For every action in the forecast, weight its features and delivered difference by their effect at the deadline. Fit the summed weighted features to the weighted delivered difference minus measured tracking error. Accumulate the two regularized normal equations scaled by .8° and .04 m/s. This is an approximation to the effect of changing past actions with subsequent feedback held fixed. Clipping and incorrect response assumptions can invalidate it. The shifted comparison rotates each encoder impulse by three reads only for assigning credit. The unchanged comparison calculates the same errors but never learns a correction.

On later offers carry collected 76 labels and altered 462 issued pitch decisions. The median of within-offer median absolute angle errors decreased from .712° to .660° and speed error increased from 192 to 227 mm/s. These proxy errors use the actor's own changing targets. Across the four [CL777](../cl777_feedback_memory/README.md) change-and-restore schedules, each release is fresh. The simulator still switches law after a passive first bounce, varies recurrent settling, and assumes camera and body geometry. The verifier replays every receipt and learned state, checks the original CL761 actions and verifies no changed commands before the first update. No physical test, retention test or promotion.

Use the CL775 environment. Generation and scoring about 280.77 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.retrospective
python -m scripts.continual.retrospective_score
python -m pytest -q tests/test_retrospective.py
```
