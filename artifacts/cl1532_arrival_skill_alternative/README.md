# CL1532 · How much lift can the arm repeat without climbing?

[Protocol](PROTOCOL.md) · [Periodic model](../../scripts/continual/arrival_skill_alternative.py) · [Solutions](results.json) · [Challenges](FOLLOWUP.md) · [Two-flight model](../../scripts/continual/arrival_skill_alternative_two.py) · [Alternating results](alternating.json) · [Arm replay](../../scripts/continual/arrival_skill_alternative_replay.py) · [Checks](replay.json) · [Tests](../../tests/test_arrival_skill_alternative.py)

**Reject a simple repeating lift and full reset as the next .62 motor.** With perfect timing and any periodic pitch waveform in a linearized model, maximum vertical speed across 6–12 reads reached only 38–84% of the required speed across four simulated setups. Allowing more time and two alternating heights still left a deficit. This bounds a particular class of steady motions. It does not cap the number of transient strikes from a drop.

## What motivates a different movement?

[CL1527](../cl1527_arrival_skill/README.md) added third lift and used much of it climbing through the previous flight. A recent [four-arm plate implementation](https://github.com/dabeet-sharma/ball-bouncing-buddy/blob/e63fc7e2a013e017e52aaa0958b22aa168bcb4eb/README.md#L41-L46) describes timing peak speed to impact, then returning the plate. Its [timing constants](https://github.com/dabeet-sharma/ball-bouncing-buddy/blob/e63fc7e2a013e017e52aaa0958b22aa168bcb4eb/bounce.py#L13-L22) give 80 ms up and 110 ms down. Its [impact calculation](https://github.com/dabeet-sharma/ball-bouncing-buddy/blob/e63fc7e2a013e017e52aaa0958b22aa168bcb4eb/bounce.py#L208-L217) converts a velocity deficit to required surface speed. The authors use different actuators, sensing and estimated response. Their reported runs have not been independently checked here.

The transferable question is whether, after recovery, the arm can again supply the speed lost on impact. A direct controller could learn an encoder response and use optical phase to coordinate joint reversals. Before training this, give the arm every possible periodic motion in a simplified model with perfect phase. No public player has access to this search.

## A necessary vertical condition

Consider a vertical flight back to the same height, one collision per cycle, negligible drag, period N reads at 30 Hz. Incoming speed and desired outgoing speed equal v = gN/60. For restitution e, upward paddle speed u must satisfy

    u = v (1 − e) / (1 + e).

At six reads the flight rises 49.05 mm and .62 requires 230.1 mm/s. At twelve reads the flight rises 196.2 mm and needs 460.2 mm/s. More time also means more energy loss. Use the first [CL1521](../cl1521_preload_feedback/README.md) prefix from each setup. Differentiate the [CL1277](../../scripts/continual/fast_impact.cpp) center height at the settled reference. Hold pan and roll fixed. Allow independent continuous-valued shoulder, elbow and wrist commands. Clip nothing in the optimization. Instead constrain every command by both 34-count position limits, eight counts per step and four counts change of step, including the wrap. This excludes hard stops that violate the step-change limit.

Convolve each axis with its measured step response, including the 96/4 split at the end of the exchange. Solve both damped flex modes for the *periodic* initial state, treating their deflections as vertical. Thus the diagnostics even allow resonance already established at the start. For each of the 22 substep endpoints in one exchange, a linear program maximizes the speed at that phase. A second program maximizes the minimum speed over all sampled endpoints within ±½ exchange. Shifting all commands cyclically covers all other exchanges. Ignore ball steering, face angle costs, quantization, onset, optical uncertainty and reversal disturbance in these programs.

## How much was available?

Entries are the best percentage of required .62 speed for each setup, maximizing separately over periods 6–12. Each cell gives exact phase / half-read window. Rigid removes the flex modes. Ideal also replaces the three servo step responses by unit responses, keeping the same 30 Hz interpolation and motion constraints.

| Prefix | Filtered arm with flex | Rigid | Ideal | Periods clearing .84 window with flex |
|---|---:|---:|---:|---|
| 151901 | 64.2 / 57.8 | 50.3 / 48.3 | 100.1 / 80.1 | 11, 12 |
| 151910 | 37.5 / 32.3 | 48.4 / 46.3 | 99.2 / 79.3 | None |
| 151919 | 84.0 / 78.6 | 49.5 / 46.8 | 98.3 / 78.6 | 10, 11, 12 |
| 151928 | 40.6 / 34.7 | 48.8 / 46.8 | 100.0 / 80.0 | None |

The ideal exact result on 151928 is .9998 before rounding. At six reads the filtered exact maxima were 67, 65, 61 and 51 mm/s. A strong initial hit can draw on a previous descent and spare arm travel. A repeating movement has to pay for its own return.

## Challenges after the initial result

**Longer periods.** Extend to 18 reads to include resonant responses near the lower flex frequency. Across 6–18 the best filtered exact phases remained below .62 demand. The last column solves e ≥ (v − u)/(v + u) for the most favorable window of each setup. This is an optimistic model boundary, with no estimate of a physical material.

| Prefix | Best period | Exact % | Window % | Nonlinear exact % with reversal | Minimum modeled e in window |
|---|---:|---:|---:|---:|---:|
| 151901 | 14 | 81.7 | 79.5 | 81.6 | .686 |
| 151910 | 17 | 74.4 | 72.8 | 74.5 | .708 |
| 151919 | 13 | 85.2 | 81.3 | 89.8 | .680 |
| 151928 | 17 | 68.7 | 66.6 | 69.2 | .730 |

**Nonlinear check.** Reissue the 104 relaxed maximizing motions for 100 cycles each through the original nonlinear body and modes, recording blade height in place of the ball calculation. With infinitesimal signed commands and vertical flex, maximum speed error against the analytic derivative was 5.4 × 10⁻⁹ m/s or less. At full amplitude with the actual normal, best exact ratios without the reversal wave were .807, .738, .849 and .677. Adding the archived disturbance sign gives the table above. Only the selected motions were checked. Nonlinear optima could differ. The reversal wave need not repeat every cycle. The replay observes the last cycle only.

**Alternating high and low.** Allow two flights lasting n and m reads each, every unordered pair from 5 through 12, with independently chosen joint trajectories across the combined cycle. Let d be the vertical change from the first to the second contact. It is linear in the same command sequence. For the first arc the required outgoing speed is gn/60 + 30d/n and its descending speed at the second contact is gn/60 − 30d/n. For the next, use m and −d. Require positive descent or zero, a launch sufficient for 45 mm rise and at least 50 mm/s lift. Optimize the smaller lift surplus over the two contacts. Permit surplus lift and ignore earlier interception. This relaxes the exact collision equations.

Of 144 combinations, 134 allowed the altitude and descent conditions. None met both lift demands. Best margins in setup order were −163, −166, −73 and −169 mm/s. Restricting to unequal periods gave −163, −172, −133 and −175 mm/s. No assertion about other duration pairs or sub-read drift.

## What would change the decision?

At .84 all four clear the vertical speed window for periods 14–18. Such flights rise about 267–441 mm, with substantial risk of losing camera coverage or permission before another impact. Even at .84 this calculation provides no feasible launch, steering or recovery guarantee. A useful next measurement is whether repeated public flights actually return that much speed at comparable incoming speeds and face poses. Keep uncertainty about later contacts separate from the opening material estimate. No changes to hardware, timing, activation or limits are suggested.

For weaker responses, separate learning **finite pairs** using the drop's initial energy and available descent from claims of sustained play. Test joint changes that limit the climb between impacts while keeping velocity, lateral containment and the final stop. A longer-run claim needs evidence of another source of motion, such as a beneficial moving contact point on a rotating face, or a different measured response. Off-center contacts also risk leaving the blade. This screen omits them, nonvertical motion, changing intervals, startup energy and aperiodic feedback. It is a mechanics diagnostic only. No policy, table or reserved evaluation.

## Reproduce

From a disposable checkout with generated CL1532 JSON absent, one numerical thread, SciPy with HiGHS and a C++17 compiler. CPU including reaped children was 18.18 s for the initial study, 24.83 s for the challenge and 4.34 s for replay, 47.34 s before rounding, excluding inspections and tests. Rebuilding changes CPU fields and dependent hashes.

```sh
.venv/bin/python -m scripts.continual.arrival_skill_alternative
.venv/bin/python -m scripts.continual.arrival_skill_alternative_two
.venv/bin/python -m scripts.continual.arrival_skill_alternative_replay
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_arrival_skill_alternative.py
```
