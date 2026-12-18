# CL551 · Check the age of vision used by the motor

[Protocol](PROTOCOL.md) · [File-only tool](../../scripts/continual/consumed_guard.py) · [Regression](../../scripts/continual/consumed_guard_score.py) · [Evidence](results.json) · [Tests](../../tests/test_consumed_guard.py)

**Use this check in place of CL534 for disconnected recordings.** Run `python -m scripts.continual.consumed_guard /private/recording --bus-ns N`, replacing N with a conservative measured transmission allowance in nanoseconds. Use the CL495 recording format. The CLI prints aggregate counts and timing only. No device access, command export or physical stop.

The CL534 arrival watchdog could accept a change at 166.67 ms based on vision exposed at 66 ms. A newer packet from 134 ms had completed at 160 ms, but the motor could only receive it at 200 ms. The regression uses a mock motor to isolate this case. The new guard refuses the stale write before calling the motor, with no later calls. A current packet at the same write passes. Tests cover the exact 100 ms age limit and prevent a nonzero change before the motor receives its first packet.

The original arrival watchdog stays active. A separate check applies on every write to the latest exposure presented to the motor, including a packet scheduled for that write. The check cannot tell whether the policy's internal estimator made use of that measurement. It checks the assigned exchange time. An independent deadline check rejects late completion against the supplied bus budget.

All four CL524 simulated recordings reproduced accepted commands with 3 ms computation and 2 ms communication budgets. Three reached the end, one stopped on loss of tracking at tick 342. All sixteen injected motor and transmission stalls stopped the rehearsal at the intended write. Encoder readings arriving at the write stopped all four tapes at tick two. With actual host computation and a provisional 2 ms bus allowance, two recordings missed deadlines at ticks 10 and 48. Timing varies with load. No real-time guarantee or powered readiness.

Run `python -m scripts.continual.consumed_guard_score`. 1.30 CPU seconds. Independent failure hypothesis and timing example from first_drop_review. Reproduction, implementation and verification by primary.
