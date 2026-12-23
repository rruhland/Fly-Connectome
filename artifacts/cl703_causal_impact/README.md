# CL703 · Learning when to move helps early strikes under corrected timing

[Protocol](PROTOCOL.md) · [Causal substep test](../../scripts/continual/causal_impact.cjs) · [All results](results.json) · [Observation and timing mechanism](../cl702_observe_first/README.md) · [Reduced simulation](../cl701_delayed_contacts/README.md)

**Use these corrected numbers for the reduced simulator.** The table-trained motor with per-axis timing learned from the current drop achieved two consecutive active contacts on 26/32 fresh offers, three on 21. It gained five pairs over a fixed advance with no displaced pair. Freezing the joint inverse while still learning timing matched all 26 pairs. Every one of the 32 online runs eventually lost the ball off the paddle. No automatic reset and no native or hardware result.

## A timing error in CL701–702

Interpolating between two 30 Hz poses let the next write affect impacts before its modeled delay. In a constructed test, holding the previous target gave upward normal velocity of 9.36 mm/s. Changing the target gave 12.38 mm/s, sufficient to gain a credit 8.33 ms into an interval even though that command has no influence until 32 ms. The corrected paths both give 9.44 mm/s with identical outgoing motion. The additional sample at receipt resolves this contact at 7 ms.

We now evaluate the model at physics substeps, splitting the interval at 7 ms for receipt and 32 ms for the pitch response knot. The curve is piecewise linear in the age of each actual target change. The other simulated drives interpolate their increments only after the assumed write receipt. Endpoint observations and the 600 Hz gravity integration are preserved. This fixes the constructed timing failure. Real intersample velocities remain unknown.

The original 16-offer comparison changed from **15/10/4 pairs** for learned/fixed/swapped to **13/12/6**. Triples changed from 14/9/2 to 10/9/2. Earlier reports remain intact for reproducibility. The original four sequential pseudo-random seeds placed initial x within 0.05 mm. They provided very little lateral diversity.

## Fresh paired experiment

Each method faced eight dispersed starts on four synthetic bodies. Each began with a fresh copy of its stated motor and timing prior. The gripper and external camera projections, visible fingertip assumption, registration, supplied encounter plane, actuator bounds and contact rule remain as in CL702. The joint inverse uses measured endpoints and acknowledged increments except where frozen. All timing learners start at a common two-read prior. The cold arm retains the table's visual and incoming-motion response, but starts without the table **joint inverse**. No bounce examples, true impact flags or identification probes precede a run.

| Joint inverse and timing | First | First two | First three | Two at 20 mm/s | Two at 30 mm/s |
|---|---:|---:|---:|---:|---:|
| Table updating, learned timing | 28 | 26 | 21 | 23 | 16 |
| Table updating, fixed timing | 28 | 21 | 13 | 17 | 9 |
| Table updating, swapped timing | 28 | 13 | 13 | 11 | 2 |
| Table updating, no advance | 23 | 0 | 0 | 0 | 0 |
| Table frozen, learned timing | 28 | 26 | 20 | 25 | 17 |
| Cold updating, learned timing | 28 | 2 | 0 | 0 | 0 |

* **Timing passed.** Learned vs fixed pairs were 16 vs 14 on the normalized curve family and 10 vs 7 on the rate-limited family. Three of the eight release seeds accounted for the five gains. Removing the largest seed across all four bodies left three gains. Learned vs swapped gained 13 without a displaced pair. The advantage held under stricter velocity criteria. Use this as a candidate mechanism.
* **Table initialization passed.** With the same timing learner, cold achieved just one pair per family. Its 28 active first contacts match the count for the trained motor but its mean first face speed was only 21 mm/s vs 47. This illustrates the limits of the cold inverse result on someone else's trajectories in [CL699](../cl699_joint_identity/README.md).
* **Updating that inverse failed the independent test.** The issued trajectory changed in all 32 comparisons against freezing. Pair outcomes were identical, with one additional triple. Frozen actually led at the stricter pair thresholds. The evidence for a within-drop learning benefit here belongs to adapting joint timing.

## Why play still ends

The online arm wrote at 108 ms on average, crossed a 0.17° measured displacement at 189 ms, and met the ball at 205 ms. Its longest active opening was five. Mean absolute height error over all contacts was 8.14 cm vs the 16 cm aim. The 32 runs all reached four collisions, including passive hops. Means by collision order expose simultaneous drift and energy loss.

| Contact | Runs | Height gained (mm) | Distance from center (mm) |
|---|---:|---:|---:|
| 1 | 32 | 146 | 13 |
| 2 | 32 | 105 | 17 |
| 3 | 32 | 76 | 20 |
| 4 | 32 | 53 | 30 |
| 5 | 25 | 32 | 47 |

The second collision was farther from center in 24/32. A useful next contrast is a learned relationship between joint changes, camera-observed face motion and subsequent visible ball direction. Test vertical and lateral changes independently and together. Require fewer displaced successes and actual sustained height. Compare with the same timing and a frozen joint inverse. Test whether a previously learned movement relationship survives returning to table play.

**Limitations.** The new releases cover initial x from about −13 to +10 mm, still close to the middle of a 76 mm radius. The seeded positions are structured. Only eight sets of release conditions and four response variants. Registered point detections, simulated fingers, a stationary ready pose, known initial body geometry, perfect field-of-view detection and simplified impacts remain major assistance. No stress of real blur, detector loss, hand association or wrist-only recovery here. No new waiting-panel claim. We do not yet know if the learned timing helps in native simulation, transfers to a new real grip or persists across tasks. Do not run on hardware.

## Verification

```sh
node scripts/continual/causal_impact.cjs | diff - artifacts/cl703_causal_impact/results.json
```

Both older panel outputs reproduced byte-for-byte under their historical settings. The fork, exact response basis, endpoint, receipt and changed-action checks passed. Full V8 execution including table reconstruction matched the cached-prior result. GitHub supplied the public files. The cloud machine still failed to start, so Node I/O and native simulation remain pending. Independent challenge and constructed flip from contrast_motion, primary implementation and replication.
