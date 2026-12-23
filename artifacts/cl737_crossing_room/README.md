# CL737 · Early preparation leaves enough travel for another lift in simulation

[Protocol](PROTOCOL.md) · [Offline solver](../../scripts/continual/crossing_room.py) · [Replay](../../scripts/continual/crossing_room.cjs) · [Audit](../../scripts/continual/crossing_room_score.py) · [Results](results.json)

**An assisted solver starting after the first hit preserved every original pair and gained 17.** Active runs from second through fourth increased from 3 to 31 on the same 48 histories. Those are eight independent releases, each repeated with two blade responses and three signs of a measured settling disturbance. This establishes simulated control authority under supplied conditions. It gives no real or learned performance estimate.

| Start of assisted control | Median lead to original third, ms | Pairs | Active through fourth, rigid / flexible | Fourth contacts | Ready | Median actual reversals | Jerk / speed, s⁻² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unchanged CL736 early | — | 23 | 3 / 0 | 36 | 20 | 12 | 659 |
| Provisional first rebound | 475 | 40 | 18 / 13 | 46 | 19 | 15 | 533 |
| Provisional second rebound | 210 | 29 | 11 / 4 | 40 | 19 | 13 | 617 |
| Second optically confirmed | 79 | 23 | 9 / 1 | 37 | 20 | 11.5 | 639 |
| Provisional second, speed only | 210 | 30 | 5 / 0 | 31 | 19 | 11 | 582 |

Every second was active. Pairs require active second and third, with local upward speed above 50 mm/s and rise ≥45 mm. All original three runs through fourth survived except one under speed only. The second cue met the screen exactly with four flexible gains on two releases. The earlier cue gained 13 flexible runs on five releases. It increased median second, third and fourth rise from 87, 54 and 18 mm to 116, 113 and 125 mm among contacts. Median absolute shaft drift after third fell from 145 to 77 mm/s. Median fourth radius still reached 59 mm on a 76 mm face. Median arm speed increased from 13.5 to 17.0°/s, path from 11.2 to 16.1° and reversals by three. These are material motion costs. Ready requires the last five readouts within .35° on all axes. Returning to original targets after the fourth can introduce extra changes.

## Intervention and limits

Replay [CL736](../cl736_first_repeat/README.md) exactly, including all measured positions and collisions. At the indicated archived cue or label and once the preceding actual contact exists, grant the solver true departing position and velocity, elasticity, arm response, pose derivatives and blade dynamics. For later contacts re-solve at the next read after impact. Assume the ball will return to Ready height. Minimize error in shaft tilt for approximate centering and in upward speed for 160 mm rise plus penalties on command acceleration, speed and final position. The speed-only control removes the tilt term. Use a first-order posture approximation and delayed joint impulse response. Preserve pending motion. Grade the issued steps after rounding with the original nonlinear geometry, actual collision timing, flexible blade and CL729 disturbance, including when a stronger strike changes the rest of the episode.

Keep pan and roll, original activation and final loss-of-permission clock fixed. Commands are limited to ±34 counts and changes to 8 counts per read. There is **no new vision** on an altered path. An archived permission interval might differ if images were regenerated. Magnitudes and simultaneous joint changes exceed the coverage of [real R8](../cl738_real_envelope/README.md). The offline assistance is forbidden in the deployed learner.

A unit test against the original flexible mode caught the sign of the damping term in the velocity response during development. Correcting it and repeating the unchanged panel moved the original provisional-second result from three to four flexible wins and the early result from seven to thirteen. No changes to the simulated plant, protocol, releases or controls. Treat the gate as a reason to test causal learning only.

## Reproduce

Use the CL736 environment, SciPy 1.18.1, Node and the pinned public real-bouncing object. About 31.34 Python CPU seconds for the final panel excluding Node.

```sh
export OPENBLAS_NUM_THREADS=1
for k in 0 1 2 3
do
    python -m scripts.continual.crossing_room "$k"
done
python -m scripts.continual.crossing_room_score
python -m pytest -q tests/test_crossing_room.py
```
