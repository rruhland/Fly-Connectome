# Desk 01 · First-contact timing without a camera survey

The new default Ready path takes the current red face as its origin and
the ball's held diameter, bounded by blade width, as its local scale.
An orange wrist sighting corroborates acquisition. Table marks can
continue without a bracketing wrist frame. The five-axis CL694 inverse
still receives actual encoder and issued-reference history. Its contact
estimate advances three 60 Hz ticks in fast exposure and four on auto,
clamped to the present tick. There is no scripted stroke. As in the
second hardware build, pitch increments are multiplied by 2.5 and
limited to 1.75° per exchange. The simulated comparator called reset
uses the original motor without that scaling or advance.

## What was measured

Both fast physical drops in the previous build expired optically.
Their active intervals covered 10 and 3 exchanges. The first elbow
target spanned 7.03° without an encoder tick of elbow movement. Wrist
flex moved 2.02°. Three command exchanges had elapsed before substantial
wrist response. This is too little evidence to identify torque, friction,
an acceleration limit, controller delay or a failed joint as the cause.
The new detector issued upward requests one 30 Hz cycle earlier on both
recorded fast camera streams using a representative fixed pose and
estimated blade extent on the test bus. These are development replays.
All four prior hardware logs still replay with the original decisions.
No new motor motion was tested.

## Simulated timing experiment

Run `python -m scripts.bouncing.desk_score --start 91600 --count 12`
from the Windows checkout with the sibling Sandbox test fixture available.
The per-attempt report defaults to `runs/desk/score.json`. Development
used seeds 91300–91307. The check uses 12 new starts repeated under
four disturbances. No motor checkpoint carries between seeds. The roles
receive the same exogenous draws. The table prior, frozen inverse and
cold inverse share observations and action limits. Unshifted retains
the scaled motor with its original timing. Hold issues no displacement.

| Motor | Moving up at first contact / 48 | Predicted 12–20 cm rises | More / fewer in-band rises than hold |
| --- | ---: | ---: | ---: |
| Hold | 0 | 28 | 0 / 0 |
| Original CL694 motor | 8 | 34 | 10 / 6 |
| Shifted frozen | 25 | 27 | 6 / 7 |
| Shifted cold | 3 | 14 | 1 / 15 |
| Shifted online | 25 | 29 | 7 / 7 |
| Unshifted online | 11 | 29 | 6 / 9 |

The online variant gained against frozen on four runs and lost on two.
Its first contact did not improve against frozen. Original CL694 gave
more in-band rises. Treat the advance as a timing experiment only.

| Conditions | Releases / 12 | Median command lead, ms | Up at contact | First rise median, mm |
| --- | ---: | ---: | ---: | ---: |
| Clear, 30 fps | 12 | 80 | 12 | 268 |
| Auto, 20 fps | 12 | 57 | 7 | 210 |
| Loaded, 30 fps, stalled elbow | 12 | 80 | 3 | 124 |
| Occluded, 20 fps | 10 | 60 | 3 | 120 |

The 300 Hz vertical simulator uses encoder quantization, clock jitter,
camera delay, missed marks, motor lag, per-axis rate limits and breakaway
error. The slower case has 4, 0 and 12°/s pitch rates and 65 ms drive
delay plus 10 ms write delay. The numbers bracket plausible failures
and are not a fitted model. Gravity, release height, restitution, starting
posture and optical scale vary. The simulated ball never leaves the
vertical axis. The evaluator estimates ballistic rise from outgoing
velocity up to eight contacts or three seconds, including passive
rebounds. Upward velocity over 0.01 m/s at first contact counts as up.
No geometry for off-center loss, frictional spin, finger contact or
blade flex is simulated. The clock study starts from noisy pixel marks,
so it cannot evaluate color segmentation. No success claim on hardware.

## Next evidence

Test short exposures on dim backgrounds against long smears at 20 fps.
Measure onset and breakaway separately from camera timing. Check for
false motion while holding or moving a ball by hand. Retain repeatable
camera and actuator failures as regressions. A good timing count by
itself cannot justify stronger output or prove sustained bouncing.
