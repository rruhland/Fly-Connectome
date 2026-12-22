# Body 02 · Which commands train the inverse?

Run `python -m scripts.bouncing.issued_score` in the
[Control 01 environment](../control01/README.md). See the [design](PROTOCOL.md).
The measured learner updates even horizons in the 60 Hz table basis only
when a new encoder sample follows a confirmed 30 Hz command. The frozen
generator still integrates its virtual stream. The update target is the
actual constrained reference increment. The simulator accepts the direct
command synchronously. The alternative broken condition rolls response
assignment across joints. Original combined counts were rerun. Frozen counts
are paired from Control 01. Reset in these JSON files is the original
combined goal with historical virtual command memory.

| Panel | Original goal | Frozen joint | Issued | Rolled |
| --- | ---: | ---: | ---: | ---: |
| [Nominal](nominal.json) | 65 | 63 | 62 | 63 |
| [Load](load.json) | 62 | 63 | 63 | 64 |
| [Lag](lag.json) | 64 | 62 | 53 | 55 |
| Total | 191 | 188 | 178 | 182 |
| First 1.5 s | 38 | 37 | 37 | 37 |

**Failed.** Changes started between ticks 28 and 54. Against the frozen
joint control, issued lost a flight on 7201 and 7301, gained one on 7303,
lost two on 7401, gained two on 7403 and lost nine on 7404. On 7403 the
rolled intervention also lost nine vs original. A small assignment change
can shift the outcome without establishing good causal adaptation.
Keep measured transition learning in a separate experimental copy. The
stronger historical controller remains a simulation and shadow comparator.
Never train a persistent physical inverse using those virtual commands.

## Sandbox test

With SO-101-Sandbox checked out beside this repo, run
`python -m scripts.bouncing.sandbox_demo`. This imports its PreviewFollower,
CartesianPath, MotionSettings and in-memory FakeBus. The demo uses the
public archived optical packets on a different body for an interface test.
Its measurements do not establish physical accuracy. 101 exchanges passed
target readback with a fixed gripper. Pause held measured positions with
torque enabled. Deadline expiry, loss of ownership and a dropped synchronized
write each ended the session. The command path rejected restart. Median and
p95 wall time were 0.55 and 0.62 ms excluding all physical I/O, capture
and rendering. Never extrapolate these timings to the physical serial bus.

The session object requires an existing, exclusively owned Sandbox follower
and verified alignment. It never connects, arms or releases anything. The
web monitor is still read-only. The stock LeLab policy loader accepts
Puffer follow checkpoints and cannot load this learner. The adapter has no
active connection to that process. Hardware timing remains unmeasured.
