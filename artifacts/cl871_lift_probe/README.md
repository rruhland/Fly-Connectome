# CL871 · The camera distinguished a small change in flight time

[Protocol](PROTOCOL.md) · [Intervention](../../scripts/continual/lift_probe.cjs) · [Simulation](../../scripts/continual/lift_probe.py) · [Measurement](../../scripts/continual/lift_probe_score.py) · [Results](results.json) · [Tests](../../tests/test_lift_probe.py)

**The public estimate and actual flight-time change agreed in direction in 19 of 20 paired activations.** Stronger motion produced a longer public interval on only 13 of 20. Median change was +5.99 ms from observations and +5.67 ms in the simulator. Both remained positive after omitting each of four histories. Neither reached 15 ms. Stop this perturbation before training. Keep the interval as a candidate observable reward.

[CL775](../cl775_launch_energy/README.md) showed large benefits from adding energy directly to the simulated ball. Here each [CL869](../cl869_rebound_power/README.md) offer receives two different policies under common initial conditions. Between the provisional opening and the first optical confirmation, project the current pitch increment onto the three-joint vertical Jacobian. Increase or reduce that component by half, preserving the perpendicular component before the usual limits. Stronger includes stronger downward preparation. Keep the position feedback without ratio carry and no other action change. No supplied impulse.

When the controller optically confirms the second transition, subtract the previous estimated encounter time from the new one. No simulator information enters that measurement. Both intervals were available on all 20 paired activations. Four missed releases never supplied an interval and remain in the behavioral denominator. The evaluator separately measures the actual interval from contact two to three. Median paired outgoing vertical speed change at the second collision was +34 mm/s. The change in absolute shaft velocity was −0.7 mm/s at the median.

| Motion | Pairs / fourth | Active / near 16 cm | Open | Jerk per speed | Reversals/s | Median excursion ° / turns |
|---|---|---|---:|---:|---:|---:|
| Unchanged | 16 / 10 | 60 / 17 | 9 | 693 | 19.90 | .152 / 10 |
| Stronger | 17 / 11 | 62 / 16 | 9 | 692 | 18.37 | .062 / 7 |
| Weaker | 15 / 10 | 60 / 20 | 9 | 725 | 18.32 | .091 / 4 |

Each method had median run two in the two-second window. Four waits each with no play permission or writes. Settling covers 500 ms at 11 common expiries. Comparing estimated changes on paired interventions cancels shared biases. It does not establish that a single measured interval reveals the effect of the chosen action on an unpaired drop. No online improvement, transfer or physical result.

Use CL869 inputs. Run `python -m scripts.continual.lift_probe` then `python -m scripts.continual.lift_probe_score`. Generation and scoring used 166.99 and 15.89 Python CPU seconds excluding Node.
