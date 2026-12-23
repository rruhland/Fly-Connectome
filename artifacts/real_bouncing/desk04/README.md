# Desk 04 · Learning the strength of the next stroke

The [finite blade test](../desk03/README.md) showed a strong first lift
could send the ball off the paddle. We tried adapting the next stroke
from measured joint response and then from apparent ball height. **The
window now reports apparent arcs. The motor interventions stay offline.**
The height effect replicated on fresh table starts. It did not replicate
on top of the continuously saved joint learner, the mode used in Ready.

## Encoder response

The first experiment compared motion at approximately 67 and 100 ms
with issued pitch goals. A response needed two or more excited axes,
a consistent direction and acknowledged observations. The result adjusts
the three pitch increments together by up to 40% and uses the starting
pose as level for strong responses. No test movements are required.
Only one of the four old physical recordings had enough matching evidence.
It showed a near-zero early response. This agrees with the recorded
shoulder and elbow but tells us little about later motion.

Run `python -m scripts.bouncing.pickup_score` for 64 paired drops,
eight consecutive new releases per profile starting at 94100. Development
used seeds 93700–93707. Relative to the ordinary desk controller, 12–20 cm
rises improved from 29 to 30. Four drops gained, four lost and removing
the largest gain reversed the result. Including full motor history scored
17 versus 30 without that intervention. A simulated action often started
with a small reversal or too little initial movement to identify speed,
and a fast actuator with delayed vision could still need a strong lift.

## Optical response

The second experiment used the near-plane reversal and observed apex.
[The estimator](../../../scripts/continual/bounce_arc.py) splits the
incoming and outgoing sightings, fits gravity-corrected line segments
and checks their intersection against a plausible blade height. It
requires at least two incoming and three outgoing marks and rejects
gaps above 108 ms. It measures height to a seen peak. A high unfinished
ascent can supply a lower bound for experimental attenuation only.
Neither hand motion nor another bouncing surface can be excluded by a
single vertical view. The arm and ball need to stay in the observed field.

The controller starts with ordinary desk pitch gain. After a drop, the
observed rise above 18 cm increases attenuation and a rise below 14 cm
decreases it, with full-scale change over 8.5 cm. Pitch increments can
shrink by up to 65%. Other axes, joint limits, timing and optical expiry
stay fixed. No height or actuator truth is an input. The two commands
below generate independent panels with reversed profile order. Both
require the sibling Sandbox fake fixture. Neither opens a port.

```text
python -m scripts.bouncing.pickup_score --optical --start 94300 --count 12
python -m scripts.bouncing.pickup_score --optical --start 94500 --count 12 --reverse-order --out runs/desk/optical2.json
```

Each panel contains 12 drops per profile. Four of the eight profiles
are new combinations of slow cameras with responsive joints, bright
light with a heavy load, uneven pitch speeds and two stalled axes.
All policies receive matching initial drops, camera noise and body
conditions. The body changes without a reset signal. Adaptive variables
start empty once per panel and carry over between profiles. Only the
two carry runs also preserve the competitive inverse between drops.
Other online roles learn during each drop from the same table start.
Frozen keeps learning from vision. Cold lacks the table motor history.
Reverse uses the complement of the learned attenuation. Soft uses
constant maximum attenuation.

| Policy | A / B rises at 12–20 cm | A / B drops with two assisted rises | A / B third contacts |
| --- | ---: | ---: | ---: |
| Passive | 25 / 28 | 0 / 0 | 89 / 84 |
| Original CL694 | 17 / 21 | 0 / 1 | 78 / 75 |
| Desk | 39 / 40 | 16 / 18 | 60 / 55 |
| Soft | 42 / 48 | 11 / 14 | 80 / 71 |
| Reverse | 32 / 47 | 10 / 15 | 68 / 68 |
| Optical, cold | 13 / 17 | 1 / 1 | 61 / 55 |
| Optical, frozen | 47 / 53 | 16 / 21 | 71 / 65 |
| Optical, online | 47 / 53 | 14 / 20 | 71 / 65 |
| Desk with carry | 40 / 38 | 21 / 16 | 66 / 60 |
| Optical with carry | 38 / 42 | 20 / 15 | 74 / 62 |

Band counts include passive and coasting rises. Assisted requires
the controller to be active, the blade moving up faster than 1 cm/s
and the ball rising at least 45 mm. Two such rises need not be consecutive.
For optical online, just 4 and 8 of the band rises came after first
contact, versus 1 and 4 for desk. Relative to desk, optical gained on
10 drops and lost on 4 in A, gained on 14 and lost on 2 in B. Removing
the largest gain leaves +6 and +11. Optical tied frozen on band counts
in both panels. With the saved inverse, the change was −2 then +4.
There is no replicated gain in repeated assisted rises.

## Independent measurement audit

The evaluator matches each estimate once to a simulated event within
40 ms, allowing for the simulator's camera delay only in scoring.
On the optical online runs, the estimate recovered 104/161 and 107/169
rises of at least 45 mm. Four and three additional estimates matched
smaller rises. No estimate lacked a nearby simulated reversal.
Mean absolute error on matched arcs was 2.74 and 3.47 mm. The 95th
percentiles were 6.92 and 8.09 mm. These are conditional results on
synthetic marks with controlled noise. Delayed detection can confuse
the first observed rebound with a later one. Of 96 drops per panel,
92 and 91 triggered by first contact, two and three triggered later
and two each were missed. No release fired during the held interval.

The four older, physical stereo records supplied no complete arc
under this estimator. They predate desk tracking. A missing estimate
cannot establish that the ball stayed still. No physical rebound,
actual camera accuracy during a bounce or real transfer is established.
