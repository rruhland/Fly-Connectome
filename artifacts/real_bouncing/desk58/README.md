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
