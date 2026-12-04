# Learning from the next ball in a continuous sequence

The arm added examples from its own legally returned and missed balls while playing 24 complete games in order. Turning learning on rescued two balls that the same frozen feedback missed on identical arrivals. Even with those rescues, the new controller earned 19 total returns versus 29 for the incumbent. Retain TT458 as the working arm.

| Same 24 native games against TT463 | Legal arm returns | Answered by opponent | Median per point | Failed playable openings | Best point |
|---|---:|---:|---:|---:|---:|
| TT458 incumbent | 29 | 28 | 0.5 | 12 | 7 |
| New body feedback, frozen examples | 18 | 18 | 0 | 13 | 3 |
| Identical feedback, updating during play | 19 | 17 | 0.5 | 12 | 3 |

Each version started from the same preassigned launches. These 24 games came from the previously measured TT464 cohort and serve as development data. Each figure counts returns within ordinary referee points. The official streak panel remains separate.

The two new controllers began with 475 labeled camera/encoder examples. The inverse that maps a desired change in body motion to joint rates was calibrated on 67 matched physical command contrasts. At each visible approach the correction draws the body toward one previously attained successful state when the current state is closer to a known failure. Only public legal-landing and point events resolve the labels. The online controller appended 205 observed examples, including those from misses, without replaying an alternative action. The three tested inputs are the lateral and vertical ball-to-blade gaps and forward blade speed. The camera-marker calibration of blade pose is inherited from TT395.

The final online policy retained all six earliest paid openings on identical deliveries. The six points totaled ten legal returns originally and ten on replay. Two shortened and two lengthened. This records retention of the openings and a loss of some previously achieved continuations. [Complete results](results.json) · [Matched actual deliveries](comparison.json) · [Final checkpoint replay](recall-summary.json)

## What changed after an already legal shot

On four initial deliveries the frozen correction moved the arm and both the old and new arm still returned the opening. We reissued the full signed controls against the same reactive opponent. The referee records and placements reproduced exactly in both versions. At the same control clock immediately before the earlier of the two opponent strikes, the largest measured joint-angle difference across all four comparisons was 0.0000038 radians. The opponent's requested target was identical. Its actual response to each changed incoming shot differed.

| Start | Old → changed point length | Absolute shift in next bounce depth | Absolute shift in next bounce time |
|---|---:|---:|---:|
| 3079 | 3 → 1 | 13.6 cm | 21 ms |
| 6979 | 7 → 2 | 14.4 cm | 148 ms |
| 13016 | 5 → 2 | 5.7 cm | 29 ms |
| 10043 | 5 → 3 | 1.6 cm | 6 ms |

This establishes a change in the next input after a successful movement. The contribution of later control actions to the final point lengths remains open. The next practice course varies the first movement continuously, lets the physical opponent produce the next incoming ball, and trains the arm on the resulting later receives. A related robotics study iteratively updated its training distribution with actual human-partner returns. [Signed replay measurements](following-ball.json) · [Abeyruwan et al., i-Sim2Real](https://proceedings.mlr.press/v205/abeyruwan23a)

For reproduction, run the seal, frozen, online and grade modes of `scripts.experimental.tt471_online_body_examples` in the headless project environment. The `tt471_recall` and `tt471_following_ball` modules reproduce the retention and following-ball measurements.
