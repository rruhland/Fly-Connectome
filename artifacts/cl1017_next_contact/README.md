# CL1017 · Failures concentrate at lower rebound

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/next_contact.py) · [Results](results.json) · [Raw trace check](../../tests/test_next_contact.py)

**Of 75 simulated starts, 17/37 produced pairs at restitution .74 and 37/38 at .83.** Exclude 13 unstarted offers only for this post-activation diagnosis. Those misses remain in the original results. Restitution is an evaluator label and unavailable to the learner.

| Nearest sessions | Offers | No start | Pairs | Started failures | Missing third | Third going down | Third slow upward or still |
|---|---:|---:|---:|---:|---:|---:|---:|
| [CL1006](../cl1006_camera_carry/README.md) | 40 | 5 | 25 | 10 | 2 | 4 | 4 |
| [CL1012](../cl1012_variable_setup/README.md) | 48 | 8 | 29 | 11 | 3 | 7 | 1 |

A pair requires hits two and three both faster than 50 mm/s upwards with at least 45 mm rise. Eighteen of 21 started failures had an active second. All 11 downward thirds followed an active second and all were at the lower rebound level. Only CL1012 met the threshold of at least half the started failures. Neither a universal timing shift nor an effect of restitution alone is established.

For downward thirds vs successful pairs, median second rise was 89 vs 129 mm, third contact radius 27.2 vs 26.8 mm, initial tilt .37° vs .36° and vertical speed −42 vs +182 mm/s. The final reported prediction before contact three was late on only 3/11 downward thirds. Median prediction error was −5.2 vs −9.0 ms. A final estimate can arrive too late to change the arm even when it predicts early. Compare the prediction available at the last physically useful command, the measured joint response and the remaining time after the preceding stroke. Keep the lower bounce and rapid reversals visible and preserve high-rebound wins.

Run `python -m scripts.continual.next_contact`. 0.10 Python CPU seconds. Archived simulation only.
