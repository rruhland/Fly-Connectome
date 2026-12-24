# CL838 · Reusing the table's preferred joint combinations cost two early pairs

[Protocol](PROTOCOL.md) · [Learned statistics](prior.json) · [Readout](../../scripts/continual/action_statistics.cjs) · [Training](../../scripts/continual/action_statistics.py) · [Paired evaluation](../../scripts/continual/desk_intervention.py) · [Records](results.json) · [Tests](../../tests/test_action_statistics.py)

**Reject the joint prior.** Reversals per moving second fell 12%, but measured jerk per speed hardly changed. Of 12 hits near the target height, only two remained in the aggregate. The policy changed the delivered actions on all 16 activated releases. It lost pairs on 83405 and 83409 and an active run through fourth on 83402 without adding any. All three losses were on the rigid tool.

| Same [CL834](../cl834_crossed_desk/README.md) preparations | Active second | Pairs | Through four | Active / in band | Open at 2 s | Speed °/s | Reversals / moving s | Jerk per speed s⁻² | After expiry ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original visual | 11 | 9 | 7 | 38 / 12 | 6 | 14.84 | 17.07 | 706 | 1.74 |
| Visual with table action statistics | 11 | 7 | 6 | 31 / 2 | 4 | 14.08 | 15.00 | 705 | 1.41 |

Each row includes two missed releases out of 18. There were no early activations or changes from the prepared references during the six held waits. Worst per-offer jerk per speed rose from 967 to 986. Maximum total measured reversals fell from 33 to 29. Per-offer motion medians include unequal activity durations. These are two-second comparisons. Only the original controller has completed flights in CL836.

## What transferred

Observe all completed reference changes over pairs of native ticks on 25 points from the 24 [CL651](../cl651_fresh_motion/README.md) carry games. Accumulate 4,162 adjacent pairs without crossing serve boundaries. Regress the three pitch increments on their previous values, retaining the uncentered innovation covariance normalized to trace three. Earlier [CL741](../cl741_action_memory/README.md) transferred a scalar persistence coefficient and also lost later strikes. This experiment transfers both cross-axis dependencies and temporal correlations. Every desk arm keeps the same online response update. The new table prior is frozen for the transfer test and never sees the scored drops.

If A predicts the next command increment, Q is the covariance of its innovation and H is the existing lift and pitch sensitivity at a given lag, the outcome sensitivity to an innovation is Dₖ = Hₖ + Dₖ₊₁ A. Accumulate Dₖ Q Dₖᵀ backward into the five-dimensional covariance. The preceding issued increment supplies the conditional mean. Return only the current update after conditioning on the current public pitch and lift goals. No rollout, action replay or future observation at decision time. The independent dense test agrees with this recursion and identity statistics recover CL761. [Preparation and simulated actuator](../../scripts/continual/first_desk.cjs) follow CL833. Reuse all CL834 assistance, including nominal grip placement and extra simulated calibration. The evidence does not establish new skill acquisition.

Use the [CL829 environment](../cl829_gripper_reference/README.md) and CL834 inputs. Run `python -m scripts.continual.action_statistics` then `python -m pytest -q tests/test_action_statistics.py`. About 76.42 Python CPU seconds excluding Node.
