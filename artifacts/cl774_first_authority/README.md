# CL774 · Release verification usually comes too late for the first strike

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/first_authority.py) · [Results](results.json)

**Keep the first passive bounce in the benchmark and focus on the next strike.** At the actual decision time just 6 of 48 starts allowed more than 50 mm/s upward velocity at first contact in this local model. An optimistic event-driven decision increased that count to 12. In 27 of the 48 even this earlier clock left no time for the modeled vertical movement to begin. Keep all release evidence and safety requirements. A clock change alone cannot cover these starts.

| Clock | Median lead, ms | Range, ms | Already late | Zero authority | Above 50 mm/s | Distinct seeds above |
|---|---:|---:|---:|---:|---:|---:|
| Actual authorization | 16.7 | −18.3 to 61.7 | 10 | 36 | 6 | 6 |
| Earliest matched input receipt | 30.3 | −16.1 to 70.7 | 6 | 27 | 12 | 11 |
| Hypothetical 100 ms lead | 100 | 100 | 0 | 0 | 48 | 28 |

All 48 starts authorized. All first contacts were passive. First measured movement above .17° came a median 110 ms after first contact. An initial 40 ms camera age was associated with a 28 ms median decision lead and 5 of 24 opportunities. For the 60 ms group these were 4 ms and 1 of 24. Earliest receipt raised these counts to 10 and 2. The two groups have different releases and some longer exposures. This descriptive split does not isolate camera age.

Use the gradual actor on all 24 [CL761](../cl761_common_lift/README.md) starts, one variant of each of eight [CL767](../cl767_sensor_switch/README.md) releases and all 16 [CL769](../cl769_reference_motion/README.md) starts. Keep all received evidence through the first verified image, take the latest required host stamp with the simulated 9 ms side or 1 ms wrist processing cost and assume an immediate rescheduled decision. No unobserved frame or earlier gate. Solve only for a velocity envelope at the original impact under the [CL737](../cl737_crossing_room/README.md) linear response, including the 32 ms onset, tool flex and existing pitch reference bounds. The 100 ms clock is purely diagnostic and would require information earlier than observed. No movement is authorized by these computations.

The 50 mm/s screen is a necessary part of the simulator's active-hit criterion. It ignores rise height, lateral offset, pitch, jitter and nonlinear contact changes. These conditional estimates cannot establish actual hits or a physical bound. No waiting-only tests or hardware changes. About .78 Python CPU seconds.

```sh
python -m scripts.continual.first_authority
python -m pytest -q tests/test_first_authority.py
```
