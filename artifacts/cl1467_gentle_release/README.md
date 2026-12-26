# CL1467 · Removing initial spin trades long runs for more first successes

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/gentle_release.py) · [Checks](../../scripts/continual/gentle_release_score.py) · [Tests](../../tests/test_gentle_release.py) · [Results](results.json)

**The higher success rate on the next contact conceals a new failure.** The livelier online player powered the second strike on 31/32 initially unspun drops vs 21/32 spinning. Three consecutive powered strikes fell from seven drops to one. No run reached four on the new panels. Of the 31 first successes on the livelier panel, 14 went off the edge at the next encounter and three lacked lift speed. A ball beginning with zero rotation still acquires spin on impact.

## Matched active play

Use the [CL1442](../cl1442_renew_motion/README.md) practiced player, changing only initial angular velocity. Two surface pairs, four setups per pair, eight releases and one hold per setup. Keep the camera placement and loss, hand drift, angled grip changes, delayed actuator responses, reversal disturbances, flex and tangential impulse. Regenerate all later observations, including new misses. First observations and commands agree to the first impact of each installation. At that collision the speed, time, height and radius match exactly, and outgoing lateral speed changes. Shoulder, elbow and wrist estimates start with table experience. The frozen control disables updates to the carried arm response. The rest of the control and camera path remains active. No new table evaluation.

| Surface | Initial spin | Arm response | First drops | Powered hits by setup | Total | Drops reaching 1 / 2 / 3 / 4 | Median |
|---|---|---|---|---|---:|---|---:|
| Livelier | Original | Online | 1,3,1,2 | 5,7,14,15 | 41 | 21 / 13 / 7 / 0 | 1 |
| Livelier | Zero | Online | 2,2,1,1 | 12,10,14,10 | 46 | 31 / 14 / 1 / 0 | 1 |
| Livelier | Zero | Frozen | 2,2,1,1 | 11,10,12,10 | 43 | 31 / 11 / 1 / 0 | 1 |
| Lower | Original | Online | 1,0,0,2 | 4,2,6,13 | 25 | 17 / 7 / 1 / 0 | 1 |
| Lower | Zero | Online | 1,0,0,2 | 6,4,7,10 | 27 | 22 / 5 / 0 / 0 | 1 |
| Lower | Zero | Frozen | 1,0,0,2 | 8,3,4,8 | 23 | 17 / 6 / 0 / 0 | 1 |

A hit requires paddle speed above 50 mm/s and rise at least 45 mm. The first contact never scores. The 128 new releases all activated, and the 16 holds stayed inactive. The same offers recur across rows. Compared with the original spin, online play improved on 15 and regressed on 12 livelier offers. It improved on seven and regressed on six lower ones. Removing setup 0 erases the net livelier gain. These controls cannot establish an advantage of a low-spin release on the user's equipment.

## What carried between drops?

In the initially unspun conditions, updating the arm instead of freezing it improved three drops and displaced one on livelier material. It improved six and displaced two on lower material, where one fewer drop reached two powered hits. The first offers within each pair were identical. Total learning gains remain positive with any one setup removed, though the livelier effect can be as small as one hit. Over matched motion, measured rapid reversals fell from 1.20 to 1.01 per second on livelier and from 1.47 to 1.35 on lower. The lower jerk measure rose slightly from 524 to 530. Small effects and repeated histories limit the inference.

The archived Desk comparison matched both optical criteria on only one of eight real records on the livelier online panel and zero on lower. Zero release spin is a controlled intervention to understand [CL1461](../cl1461_flight_credit/README.md). We do not know the physical release spin. [CL1469](../cl1469_second_impulse/README.md) studies sideways acceleration as a possible learning signal.

Reproduce from repository root with `python -m scripts.continual.gentle_release SLOT` for slots 0–15. For each combination of cl1434 or cl1420 with vision or frozen run `python -m scripts.continual.gentle_release_score PANEL MODE`, then run the scoring module with no arguments. Reported generation CPU 691.73 s and scoring 154.99 s. Timing counters exclude some subprocess work.
