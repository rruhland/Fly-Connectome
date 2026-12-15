# CL267 · Table calibration carried into eight wrist-only white-ball releases

[Watch the eight comparisons](white-ball.mp4) · [Protocol](PROTOCOL.md) · [Runner](../../scripts/continual/color_drop.py) · [Grader](../../scripts/continual/color_drop_score.py) · [Results](results.json) · [Film source](../../scripts/continual/color_drop_film.py)

The arm kept the ball going to the two-second cutoff on **8/8 fresh simulated drops** after 11 table shots, 3/8 after one and 0/8 without the correction. A matching set with six consecutive sightings withheld also reached the cutoff on 8/8. Each release used one gripper camera, a different table history, and one of two previously untested combinations of gravity, ball and paddle mass, motor gain, drag, friction, damping and command delay.

| Ball and control | First drift median, mm | Flights A / B | Active at 2 s A / B |
|---|---:|---:|---:|
| White, no correction | 65.6 | 6 / 6 | 0 / 0 |
| White, one table shot | 50.3 | 13 / 10 | 2 / 1 |
| White, 11 table shots | 21.2 | 20 / 21 | 4 / 4 |
| White, 11 shots and a 100 ms gap | 21.2 | 22 / 22 | 4 / 4 |
| White, 11 shots with old orange detector | 18.0 | 11 / 10 | 0 / 0 |
| White, prior CL141 visual calibration | 13.6 | 20 / 21 | 3 / 4 |
| Orange, no correction | 65.6 | 6 / 6 | 0 / 0 |
| Orange, 11 shots | 21.2 | 20 / 21 | 4 / 4 |

Each panel has four paired releases. Every registered criterion passed separately on both panels. Eleven shots reduced drift versus one on seven releases and versus zero on all eight. The older visual calibration gave less drift on every release despite losing one at the end. Even without a single ball detection the old detector variant earned 21 flights and had lower median first drift. Initial ball placement and the designed motion already do considerable work here. Judge by continued control as well as first flight.

## How the comparison works

[CL194](../cl194_visual_mapping/README.md) learned a distribution over the gain relating an image coordinate to a wrist correction from the rewards of chosen table shots. Reuse [CL197](../cl197_mapping_drop/README.md) histories, including passive visual calibration and prior motor practice. Only the first wrist image of the new tool and the carried gain set the correction. The [CL266](../cl266_ball_color/README.md) detector uses the public 384 × 288 RGB stream from a 124° gripper camera at 60 Hz. No bounce practice or updates. The CL070 motor was designed for bouncing. The evidence concerns transfer of calibration under changed visual and physical conditions. All releases took place in simulation.

In the gap condition the observer supplied no ball position for six commands after the first twelve detections. All eight actually withheld six valid sightings. Commands changed on all eight trials. The first drift stayed identical and flight count rose from 41 to 44. These censored short trials do not establish that dropped frames help or that recovery works at other phases. The eleven-shot orange and white commands were identical on seven of eight releases. Without correction white missed more frames, yet orange and white had the same survival and first drift. The detector's weakness against gray backgrounds remains relevant.

## Verification

All 64 trajectories have a saved RGB digest, joint and command histories, raw and delivered sightings, exact public reissue and a second native replay with collision verification. Before and after the switch we checked that the frozen table distribution and its table decisions were unchanged. That check cannot measure forgetting during active updates. The video re-renders the three displayed roles and checks hashes, observations, commands, final motor memory and event records. The spectator camera and ball marker are only for the viewer. End frames are held. The blacked-out inset shows when the controller received no position.

The trials took 239.27 worker CPU seconds including replay, excluding separate scoring and video. Under CL161 settings run `python -m scripts.continual.color_drop INDEX` for 0, 3, 4, 7, 9, 10, 13, 14 then `python -m scripts.continual.color_drop_score`. Run `python -m scripts.continual.color_drop_film TEMP_DIR SLOT` for slots 0 through 3 and omit SLOT to join. Camera color, mount, light and timing remain idealized. No real drop or hardware operation.
