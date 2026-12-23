# CL700 · The memory distinguishes bodies. Its lead rule fails reversals.

[Protocol](PROTOCOL.md) · [Learning code](../../scripts/continual/execution_memory.cjs) · [Test](../../scripts/continual/lag_probe.cjs) · [Results](results.json)

**Keep the body-memory test. Reject the lead rule.** After a full restart the correctly paired memory beat swapped memory on all 32 synthetic tracking comparisons. The increase in error just after changing direction makes the controller a bad choice for a bounce test.

| Mean absolute error in degrees | Curve | Rate limit | Curve reversals | Rate limit reversals |
|---|---:|---:|---:|---:|
| Correct memory | 0.368 | 0.281 | 0.589 | 0.400 |
| Other body | 0.426 | 0.394 | 0.608 | 0.406 |
| Rotated residuals | 0.404 | 0.329 | 0.374 | 0.280 |
| Unchanged request | 0.431 | 0.333 | 0.360 | 0.273 |
| Fixed two-read lead | 0.346 | 0.320 | 0.498 | 0.381 |
| Smoothed tracking feedback | 0.955 | 0.652 | 1.079 | 0.796 |
| Learn from zero on this episode | 0.378 | 0.295 | 0.522 | 0.366 |

For the curve pair, error with matched vs exchanged memory was 0.353° vs 0.425° and 0.384° vs 0.427°. For the rate-limited pair it was 0.259° vs 0.382° and 0.303° vs 0.407°. Each pair passed the 5% screen and retained the advantage without its largest gain. The same eight goal streams recur on each of the four simulated bodies. These are paired contrasts on eight independent seeds, not 32 independent replications.

## What did the learner remember?

Each joint accumulates a regression of target minus encoder against its eight most recent acknowledged changes. A delayed step creates a shortfall until the axis catches up. Summing that response estimates the time lost under constant-speed requests. Apply the estimate to the desired velocity averaged over the last two intervals. The fitted lead for the first two axes flipped from 4.00 and 1.80 reads to 1.79 and 4.00 on the curve pair and from 4.00 and 0.42 to 0.35 and 4.00 on the other pair. Four is the cap. No condition label entered the fit.

Each learner trained for three 70-read episodes on its own writes. Each probe restarted from rest with a new input sequence and the persisted regression only. There was no steering data from the future, no pending command history and no trajectory preview. The feedback control smoothed previous-target minus encoder with a 50% current weight, then added that residual to the new request. The unmodified request is the zero-lead and zero-memory control. Each body exchanges only the first two axes relative to its partner.

The matching memory reduced first-eight-read error from 0.351° to 0.160° and 0.282° to 0.136° vs unchanged targets. But average commanded travel rose from 12.65° per joint per episode to 22.07° and 19.60°. In an exploratory signed check at reversals, the encoder lagged the new direction on 94% and 87% of the first three samples respectively. This includes delayed motion still in progress. Velocity extrapolation is especially vulnerable here.

## Scope and reproduction

The first family interpolates [CL696](../cl696_desk_response/README.md) gains normalized by the final coefficient to isolate timing. The second has three, zero and one cycles of delay, first-order response rates 0.40, 0.78 and 0.52, a 0.04° deadband and a 0.55° per-cycle limit. Both quantize measurements and accepted targets, allowing at most eight counts per exchange. This distinguishes retention from controller state under controlled conditions. Neither family validates a physical actuator, collision, real camera or table skill. A commanded target is supplied each read for this test only.

The test separates the desired trajectory from the execution correction as in the distinction between desired state and feedback in [Drake's inverse dynamics controller](https://github.com/RobotLocomotion/drake/blob/master/systems/controllers/inverse_dynamics_controller.h). Here the output is a joint target and no rigid-body parameters are supplied to the learner.

```sh
node scripts/continual/lag_probe.cjs | diff - artifacts/cl700_execution_memory/results.json
```

V8 ran the calculation, restart checks, input timing checks and issued-action tests with the public CL696 JSON. Node file I/O and native simulation await cloud recovery. No hardware interaction.
