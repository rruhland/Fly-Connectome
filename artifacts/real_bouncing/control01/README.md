# Control 01 · Repeated bouncing with a goal after table tennis

Run `python -m scripts.bouncing.control_score dev nominal load lag` from
the root with dependencies from [the local guide](../../../REAL_BOUNCING.md).
On Windows use `$env:MUJOCO_GL="glfw"`. Reproduction used single-threaded
OpenBLAS and OMP, MuJoCo, the Python orange-pixel detector and the original
TT1060 qualified-flight score. GPU, rendering and library differences can
affect detections. See [the predeclared test](PROTOCOL.md). The fixed stereo
rig differs from the CL694 research rig. Scores here are within this rig.

| Motor | Nominal | Load | Lag | Total | First 1.5 s | Height MAE (mm) | Reached 6 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CL694 reset | 54 | 56 | 48 | 158 | 40 | 28.40 | 6 |
| CL694 joint frozen | 40 | 43 | 66 | 149 | 39 | 25.97 | 6 |
| Cold inverse | 21 | 17 | 17 | 55 | 50 | 65.74 | 1 |
| Direction and height | 65 | 62 | 64 | 191 | 38 | 24.22 | 11 |
| Same with joint frozen | 63 | 63 | 62 | 188 | 37 | 22.93 | 11 |
| Direction only | 67 | 63 | 64 | 194 | 40 | 24.90 | 12 |

The joint inverse uses pooled public movements from the first eight games
of CL651 carry/live-3, reconstructed with the CL683 averaging rule. CL694's
motor replay check runs at startup. Direction uses the predicted landing
offset from the current fitted flight. Height adjusts axial drive from the
estimated incoming speed on each new flight. The goal uses a 16 cm rise.
Contact labels and actual rise enter scoring only. Frozen refers to the joint
inverse. All other optical and bias updates are left in place.

The combined variant passed the specified screen, gaining 33 (22 excluding
the largest gain), with 6 wins, 2 ties and **4 losses**. Losses were 7204
(−2), 7302 (−1), 7304 (−4) and 7404 (−1). Actions first differed on ticks
10–24. CL694's expiry triggered twice and the combined variant's never did.
Scores include these runs. A six-second cap censors longer success. The cold
motor got more early flights with substantially different heights. Counts
reward shorter flights. Height MAE includes only qualified flights.

Most of the gain is compatible with simple centering feedback. Updating
the joint inverse buys three visits to a qualified apex over the same
goal with frozen joints and costs one on the load panel. Height regulation
gives up three bounces for 0.68 mm lower error versus direction alone.
There is no strong evidence yet of superior motor adaptation or a general
solution. These are twelve distinct launches across three bodies, with no
hardware, moving-camera, additional collision audit or unsurveyed view test.

Individual records include the first differing command tick, estimated
rise updates, achieved flight rises and termination reasons for
[development](dev.json), [nominal](nominal.json), [load](load.json)
and [lag](lag.json).
