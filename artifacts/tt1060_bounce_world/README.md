# TT1060 · One ball over a paddle

[The environment](../../scripts/experimental/tt1060_bounce_world.py) uses the regulation table, clamped SO-101 arm, grasped 152 mm paddle, 40 mm ball and native 480 Hz contact solver. The far arm receives zero commands, has no collision mask and is invisible. Each release starts at the level TT24 ready posture. The environment uses no bounce demonstrations or controller.

**Mounting caveat.** The inherited TT19 blade intersects the adjacent gripper by about 3.4 mm at rest. [TT1063](../tt1063_bounce_replay/README.md) checks the overlap separately from the historical nonadjacent clearance test. [TT1064](../tt1064_clear_grasp/README.md) includes a corrected physical variant and independent replay. Call out which mounting geometry accompanies a result.

## Control and observations

```python
from contextlib import closing
from scripts.experimental.tt1060_bounce_world import BounceWorld

with closing(BounceWorld()) as world:
    world.reset(0)
    while True:
        optical, joints, target = world.observe()
        command = player.step(optical, joints, target)
        if world.step(command):
            break
    evidence = world.record()
    world.reissue(evidence)
```

Supply the player with public task constants, joint bounds, current observations and any earned score. Keep the environment and evidence in the evaluator. The camera estimate gives position in metres and velocity in metres per second. The world axes run laterally, away from the near edge, and upward. The position update uses native orange-ball RGB detections from both fixed cameras. Velocity uses adjacent measurements at 60 Hz, so the first reading and any unpaired readings are missing. [TT1061](../tt1061_wrist_bounce/README.md) also supports a wrist camera alone or paired with the left camera.

The controller issues a six-element normalized joint rate every 1/60 second. The first five values must each fall in [−0.8, 0.8] and the gripper stays at zero rate. Each servo reference changes by at most 4.16 rad/s on an active axis, clipped to the native joint limits. MuJoCo applies the speed-dependent force envelope. The target reading is the issued reference, including in runs with a hidden delay before actuation.

## Release and scoring

The nominal blade center is (0, −0.994, 1.1044) m. Independent uniform draws offset the initial ball center by up to 12 mm in each horizontal coordinate, with a height of 200–280 mm above the blade. Initial speed components range from −25 to +25 mm/s horizontally and −150 to −20 mm/s vertically. The ball starts without spin. After release, the native contacts, gravity, drag and lift determine its motion. The optional aim is 120 mm of rise.

One score requires all of these observations from the referee.

- The falling ball meets an upward face at more than 0.25 m/s downward. The contact normal has upward component above 0.55 and absolute alignment above 0.95 with the disk axis.
- Contact ends within 32 ms. Upward launch speed exceeds 0.25 m/s.
- Before another contact, the ball rises at least 45 mm above impact, remains airborne for at least 65 ms and achieves at least 10 mm of surface separation. Credit arrives once, at the apex.

Short hops can go uncredited while the ball remains in play. A drop, contact with anything except the blade, a rim or underside strike, sustained rest, a lost grip or an arm collision ends the trial. There is no automatic reset or task time limit. A tape stopped early with no terminal reason represents a censored trial.

For [physical transfer tests](../tt1075_held_physics/README.md), the evaluator can construct a fresh world with fixed multipliers for ball or paddle mass, gravity, drag force, paddle stiffness, damping or friction, servo gain, armature and available torque. The delay counts 480 Hz steps. The profile never enters the sensor packet.
