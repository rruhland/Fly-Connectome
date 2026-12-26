# CL1222 · When can the arm still make both lifts?

[Protocol](PROTOCOL.md) · [Diagnostic](../../scripts/continual/joint_margin.py) · [Results](results.json) · [Tests](../../tests/test_lift_duration.py)

**By the time the camera confirmed the first rebound, none of seven weak cases in the [changing panel](../cl1219_response_return/README.md) had enough modeled speed at both recorded collision times.** This motivates changing the flight itself before the second hit.

Select CL1219 carry drops that powered contact two and touched a third time. Apply [CL1084](../cl1084_short_energy/README.md) to compute the least upward face speed for 45 mm rise, with a 50 mm/s floor. Hold the incoming ball and normal at their recorded values. Use the joint coefficients learned at each decision and the four [CL758](../cl758_table_tool/README.md) tool responses. Subtract each required speed and maximize the minimum remaining margin across models and upcoming contacts via [CL1087](../cl1087_first_write_frontier/README.md). Once contact two has passed, require only the speed at three. Enforce rate and travel limits in continuous encoder counts, with no orientation constraint. The stricter variant also limits changes in step to eight counts. This evaluator uses future labels unavailable to the arm.

| History and response | Selected | Required speed at two / three, mm/s | Possible at opening estimate | First confirmation | Next provisional cue | Actual pairs |
|---|---:|---:|---:|---:|---:|---:|
| Changing, .57 | 7 | 109 / 335 | 1 | 0 | 0 | 0 |
| Changing, .76 | 10 | 50 / 50 | 10 | 10 | 10 | 6 |
| Steady, .57 | 7 | 86 / 292 | 3 | 1 | 0 | 0 |
| Steady, .76 | 9 | 50 / 50 | 9 | 9 | 9 | 4 |

Numbers are medians or drop counts. In the changing weak group the three decisions were a median 340 ms before, 99 ms before and 30 ms after the second collision. Median margins were −43, −71 and −232 mm/s. Limiting abrupt changes left the same feasible counts. Even using the average tool response gave zero at first confirmation. The steady weak group excludes one powered second with no third collision.

**Model limitation.** At confirmation, replaying the eventual commands with the current model gave median signed third-speed errors of −50 and +93 mm/s on changing weak and strong drops. A movement changes the next collision, pitch and ball speed. Neither a positive nor a negative margin proves physical reach. [CL1223](../cl1223_lift_duration/README.md) tests an actual policy change. [CL1224](../cl1224_paired_reach/README.md) checks physical branches in simulation.

Run `python -m scripts.continual.joint_margin`. Python CPU 5.47 s.
