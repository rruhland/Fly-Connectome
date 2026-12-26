# CL1263 · How much farther will the arm move?

[Protocol](PROTOCOL.md) · [Read-only replay](../../scripts/continual/live_travel.py) · [Evaluation](../../scripts/continual/live_travel_score.py) · [Results](results.json)

Predict three reads ahead immediately after each write. Two intervening commands are still unknown. Fit the residual on top of the CL952 table response assuming a constant target. Inputs per joint are eight target changes, three measured increments, the gap to target and the table prediction. Train on 1,621 completed CL1251 simulated windows. Start with those weights and fresh confidence, learn as each delayed reading arrives and reset pending windows at activation boundaries. Cold starts with zero residual. Reset restores the transferred weights every activation. Impulse updates the original response on each read and assumes no further changes.

Use previously examined Desk 65 recordings 51–55 and 57–58 in order. Exclude 41–50 and 56 as model development sources. Median three-read interval 100.0 ms, range 99.06–101.07. Separately test 31 started CL1253 balanced simulations from the first active write, resetting learned state between rooms. The missing start has no command history to score. Last three forecasts per activation expire unscored, 21 real and 93 simulated. All comparisons use the same completed windows. Turns are reversals of commanded local lift after ignoring changes below .5 mm. Holds require three unchanged writes after recent movement and are identified after replay.

Mean absolute error in estimated lift over the next three intervals, in mm. Lift is the projection of the three encoder changes through the local Ready geometry. This misses blade flex and other motion outside the encoders.

| History | Count | Still | Table | Impulse | Frozen | Online | Reset | Cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recorded first activation | 26 | 6.39 | 1.85 | 1.81 | 1.52 | 1.74 | 1.74 | 2.18 |
| Recorded later | 128 | 5.27 | 2.14 | 1.43 | 1.70 | 1.47 | 1.63 | 1.57 |
| Recorded turns | 23 | 2.84 | 2.02 | 1.65 | 1.42 | 1.37 | 1.40 | 1.71 |
| Recorded holds | 22 | 1.43 | 1.36 | 1.40 | 1.26 | 1.26 | 1.32 | 1.05 |
| Simulated turns | 256 | 5.51 | 2.47 | 2.02 | 1.51 | 1.21 | 1.31 | 1.39 |
| Simulated holds | 120 | 2.61 | 1.70 | 1.36 | 1.36 | 1.21 | 1.28 | 1.21 |

On 13/23 recorded turns and 212/256 simulated turns, net motion was over .5 mm in the old direction. This measures displacement over a window with subsequent commands. It cannot establish end velocity or identify the cause of vibration. Recorded turn pitch MAE was .294° online and .281° frozen.

The simulated turn gain persists outside the best room at 36% vs updated impulse and 20% vs frozen. On Desk 65, removing activation 54 leaves a 5.7% gain vs impulse. Removing 53 gives an 11.9% loss vs frozen. The 10% requirement fails. Keep as a diagnostic. The original updating impulse is slightly better across all 154 recorded windows (1.49 vs 1.52 mm). Windows overlap. Controllers and command distributions differ between simulated and recorded histories.

Run `python -m scripts.continual.live_travel_score` from a checkout containing the public real-bouncing Git object. Python CPU 2.94 s. [Review a new file](../../docs/reconstruction/BOUNCE_CHECKS.md#check-motion-after-a-reversal) with NumPy alone. No physical operation or release decision.
