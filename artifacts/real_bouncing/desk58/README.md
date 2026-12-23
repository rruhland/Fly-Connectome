# Desk 58 · Physical wrist and lift checks

The 20 fps desk cameras and joint logs on December 23 showed two distinct
problems. A detected release can still give the arm too little time to
move. A sustained lift can reach the drive output limit without the
elbow following the target.

## Opening command

The first recorded drop used the standard controller. Its rounded wrist
target moved 1.05°, held briefly and backed off at 101 ms. Replaying the
same observations through the Desk 55 maximum opening changed the first
unrounded wrist request from 1.10° to 1.75° with the other axes unchanged.

All four subsequent physical triggers with the stronger opening issued
1.76° after rounding at 35°/s and output 150. First acknowledgements came
12–14 ms after the activation sample. Three attempts showed at least
0.25° of wrist movement after 132–136 ms. The shortest observation ended
at 100 ms. In the three attempts with an estimated crossing, the predicted
arrival was 10–54 ms after activation and estimated lift there was zero.
Contact was unverified. Later lift peaked at 38.5 mm on one attempt.

## Sustained 1.75° lift and return without a ball

Each test requested the same 500 ms upward step on all three pitch axes.
Acceleration was 100 raw and the gripper limit stayed at 150. Lift and
speed are estimates from encoders and the paddle model. Saturation counts
use the absolute elbow load during the commanded upward interval.

| Speed limit | Arm output | Elbow at cap | Lift | Peak upward speed | Return |
| --- | --- | --- | --- | --- | --- |
| 35°/s | 150 | 14/15 | 4.8 mm | 35 mm/s | Complete |
| 35°/s | 150 | 15/15 | 7.1 mm | 46 mm/s | Complete |
| 70°/s | 300 | 3/15 | 19.9 mm | 135 mm/s | Complete |
| 70°/s | 300 | 3/15 | 18.7 mm | 133 mm/s | Interrupted during return |

The faster pair also started about 10° away at the elbow and 8° away at
the wrist. These are combined profile observations at two different
poses. They do not isolate the effect of speed, output or pose.
The last return entered Hold after a 43.7 ms feedback read and a verified
write brought the exchange to 50.47 ms.

In the completed faster lift, the table mark rose 24.5 px from its
pre-lift median, passed 11.3 px below that baseline 260 ms after the return
command, then rose 11.8 px in 96 ms. The camera oscillation outlasted the
main joint movement. Flex, drivetrain play and camera movement have not
been separated. Compare a tapered return at the same pose before
attributing it to a particular component. These lifts establish neither
ball contact nor a learning gain.

## Larger opening and automatic return

After a gap in active joint sampling, Ready now discards the interrupted
attempt and starts a fresh return to the saved pose. Esc still holds.
With the initial two-view profile, one of eight physical drops issued a
2.99° first step. Five had a usable crossing estimate. Estimated lift at
that instant was 0–0.6 mm even though later peaks reached 87.6 mm. All
eight ended with an expired optical stream. The return worked in the
operator's test. Continued bouncing was not verified.

The revised profile allows 110 ms between wrist samples while preserving
the 75 ms age bound for the latest image. It measures oblique wrist motion
in local ball radii. Only a new pair of sightings on an already triggered
release can increase an upward increment. Independent replay reproduced
the eight original command sequences. With the new rule six of their
opening observations qualified, including the previous one. The others
had a missing or repeated wrist frame. This is an in-sample command
comparison, not a physical test of the revised rule.

## Simulation reference

[Watch CL694 at normal and quarter speed](CL694-bouncing.mp4).
This spectator render reissues the recorded commands from
[trial 4](../../cl694_encounter_repeat/reset-3.json.gz) in the local
MuJoCo wrist world with the saved release, physics, blade twist and
6 mm neck extension. It shows the first 5.17 simulated seconds through
13 scored flights. The archived trial eventually ends on a rim or
underside contact. Local physics diverges slightly in later flights
so this is not a frame-exact reproduction. The paddle center ranged
from 7 mm below to 12 mm above its initial height. The peak vertical
speed was about 191 mm/s, estimated by centered differences at 60 Hz.
