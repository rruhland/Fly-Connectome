# CL927 · The first inward observation predicted the direction of 92 of 93 turns

[Protocol](PROTOCOL.md) · [Online prediction](../../scripts/continual/early_motion.py) · [Results](results.json.gz) · [Tests](../../tests/test_reverse_reach.py)

**Test preparation in native play.** Predict the average of the first six joint reference increments the arm will issue after the cue. The learner reads the first public optical position and velocity after the previous return with inward velocity beyond .85 m/s. It uses local ridge regression over up to 32 similar packets. After the commands are available, add their average to memory, including failures. No future observation, delay, outcome or opponent label enters the query. The comparison two cycles later concatenates the two packets, repeating the first if the second is missing. If the cue arrives first, predict zero.

| History on 113 CL914 follow-ups | First reading error | Two cycles later error | First direction correct / 93 |
|---|---:|---:|---:|
| CL909 then update | .01222 | .01032 | 92 |
| CL909 fixed | .01287 | .01048 | 92 |
| Restart and update | .01625 | .01575 | 85 |
| Rotate previous labels | .03987 | .04023 | 45 |
| Stay still | .04873 | .04873 | 0 |

Error is the mean Euclidean distance in five joint increments in radians per cycle. Score direction when absolute pan exceeds .01 rad per cycle. On the first reading the median lead was 11 cycles at 60 Hz and 81 turns were correctly predicted with at least four cycles available. Two cycles later this fell to 69, with four missing forecasts counted. Continuing from 159 CL909 follow-ups improved error by 5% against frozen and 25% against restart. Frozen matched the direction score.

On the twelve [CL926](../cl926_preparation_time/README.md) candidates, the first reading gave eleven timely correct directions, the later one nine. Five of these twelve belong to CL909 and use only prior examples within that panel. Selection used hindsight only for diagnosis. The experiment predicts the actor's own choice including mistakes. No improvement to returns has been established. Test whether extra travel toward the predicted side can preserve prior wins while improving the exits on difficult shots.

Run `python -m scripts.continual.early_motion`. Recorded CPU .83 s.
