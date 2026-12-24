# CL772 · Repeated vertical lift has a narrow speed budget

[Protocol](PROTOCOL.md) · [Physical diagnostic](../../scripts/continual/repeat_capacity.py) · [Independent dynamics test](../../tests/test_repeat_capacity.py) · [Results](results.json)

**The rigid simulation model fell short at 16 cm even in the most favorable timing case at .70 restitution.** Sustaining the nearest whole-number flight interval needs 317 mm/s of paddle speed. The two rigid estimates reached 300 and 297 mm/s at best. At .84 restitution the requirement fell to 156 mm/s. The flexible model allowed higher peaks around this period but sharply lower speeds on very short flights.

| 11 reads, 165 mm, highest available mm/s | Rigid | Rigid, swapped | Flex | Flex, swapped |
|---|---:|---:|---:|---:|
| Exact phase | 300 | 297 | 476 | 388 |
| Timing uncertainty ±16.7 ms | 267 | 263 | 455 | 371 |
| Same uncertainty, bounded change of command speed | 252 | 248 | 431 | 357 |

Swapping exchanges the shoulder and elbow response and multiplies the flex frequency by 1.27. In each of the three rows all 20 phases passed the speed floor for either flexible tool at .70 and none did on rigid. All four passed at every phase at .84. Each entry is the best result across starting phases, with one common reference cycle required to have at least that much speed over the entire indicated time window.

## Why aiming lower may fail

A shorter flight requires less lift but leaves less time to move back and accelerate again. Here is the final, smoother comparison over all periods. At eight reads the rigid estimate can supply 258 mm/s for a precisely timed impact on the original joint order. With uncertainty and the command smoothness condition it supplies just 182 mm/s. This leaves little margin if a failed lift shortens the next flight.

| Reads | Rise mm | Speed needed .70 / .84 | Rigid | Rigid, swapped | Flex | Flex, swapped |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 49 | 173 / 85 | 94 | 94 | 34 | 76 |
| 7 | 67 | 202 / 100 | 141 | 138 | 90 | 228 |
| 8 | 87 | 231 / 114 | 182 | 178 | 195 | 366 |
| 9 | 110 | 260 / 128 | 207 | 202 | 317 | 373 |
| 10 | 136 | 289 / 142 | 235 | 231 | 417 | 372 |
| 11 | 165 | 317 / 156 | 252 | 248 | 431 | 357 |
| 12 | 196 | 346 / 171 | 272 | 268 | 432 | 356 |

## What the calculation means

I reviewed [Tedrake's discussion of the line juggler and the map between successive impacts](https://underactuated.mit.edu/simple_legs.html) and the [open-source calculation of required normal speed](https://github.com/chouhananand/table-tennis-robot-sim/blob/main/tt/juggle_law.py). Equal vertical launch and incoming speeds at a fixed height simplify the impulse relation. For flight time T, the rise is gT²/8, incoming speed v = gT/2 and required upward speed v(1−e)/(1+e). No mirror trajectory or controller from those sources enters the learner.

Take first differences of the [CL737](../cl737_crossing_room/README.md) linear pitch and normal velocity step kernels, then sum coefficients for reference positions at equal phase in previous cycles. Allow at least thirty flex decay times. For each of the 20 initial phase offsets and a specified response, solve a linear program maximizing the minimum speed over the evaluation times. Use continuous reference counts within ±34, steps within ±8 counts and pitch within one degree of horizontal at each required time. The smooth condition also bounds second differences by eight counts. Verify the convolution against an independent numerical integration of the response knots and flex over a random periodic input, including the .96 exchange boundary.

These are offline calculations with known motion response. The only saved outputs are scalar estimates and scores. The actor has no repeat schedule. Feasibility here only tests a speed component. The approximation omits recurrent jitter, quantization, drag, surface rotation away from center and nonlinear motion. Fixed periods and identical return heights exclude other viable behaviors. No inference about hardware limits. [CL773](../cl773_capacity_uncertainty/README.md) challenges the assumption of an exactly known body.

About 5.89 Python CPU seconds including the linear programs. Use the CL760 environment.

```sh
python -m scripts.continual.repeat_capacity
python -m pytest -q tests/test_repeat_capacity.py
```
