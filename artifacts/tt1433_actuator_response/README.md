# Opposite commands can yield the same paddle motion

On **15 of 18 failed fast wing contacts**, a single small pan intervention in opposite directions produced identical pan angles and paddle velocities at the last full control before touch. The two resulting target positions differed by 0.051 rad at the median. This supports measuring the physical movement produced by a practice attempt. Different numerical commands can supply little new evidence.

The [diagnostic](../../scripts/experimental/tt1433_actuator_response.py) records how often actual actuator force reaches either current native bound, including the motor's speed-dependent envelope. Reissue all 74 touched approaches. Add ±0.30 to pan three controls before the last complete precontact sample and clip to the usual ±0.80. Hold all other issued commands fixed. The referee selects the intervention time. No control policy can use this clock. Earlier contact can affect one comparison outside the wings.

| Group | Count | Median fraction of last four intervals at pan limit | Zero velocity difference | Median norm of velocity difference |
|---|---:|---:|---:|---:|
| Fast wing faults | 18 | 100% | 15 | 0 |
| Fast wing wins | 11 | 100% | 7 | 0 |
| Other faults | 10 | 100% | 7 | 0 |
| Other wins | 35 | 100% | 15 | 0.065 m/s |

Force clipping is common on wins too. It helps explain insensitivity to small edits and cannot classify failures by itself. [TT1438](../tt1438_effort_probe/README.md) uses a learned command center to increase motion differences without access to motor forces.

The first invocation tried to compile inside a temporary scorer replacement and stopped before scoring. Run `.venv/bin/python -m scripts.experimental.tt1434_force_review 0` to build the two instrumented variants first. [Wrapper](../../scripts/experimental/tt1434_force_review.py) · [Plan](protocol.json) · [Results](summary.json)
