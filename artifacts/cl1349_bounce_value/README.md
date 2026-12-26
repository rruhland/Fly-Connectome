# CL1349 · Learn from how high the ball actually went

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/bounce_value.py) · [Scorer](../../scripts/continual/bounce_value_score.py) · [Results](results.json)

A side camera can help choose between preparations after a release. On 256 simulated releases from four paired development panels the observer estimated 244 of 251 physical second rebounds with **2.30 mm** mean absolute error and 140 of 159 third rebounds with **5.13 mm** error. No estimates for physically absent contacts. This includes passive contacts.

The [two-arc fit](../cl1348_arc_crossing/README.md) uses camera positions, timestamps and the apparent size of a held ball. It assumes a fixed side view, a 20 mm ball radius and Earth gravity. Use only after the current flight ends. Simulator labels enter the grader alone. Estimates for the second rebound agree within .001 mm with earlier absolute estimates where available.

In 15 matched cases the two preparations differed in whether the second hit was powered. Four lacked one or both estimates. Among the remaining 11, greater estimated rise picked the powered hit ten times. A 45 mm cutoff picked it seven times with four ties. Of eight changes in consecutive pairs, only three were measurable. All three agreed. A missing arc is ambiguous. This small sample cannot validate a physical reward or establish the quality of a new policy.

Run `python -m scripts.continual.bounce_value_score`. CPU 4.07 s.
