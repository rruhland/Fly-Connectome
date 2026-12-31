# CL2062 · Can the arm recover lift while steering?

**Keep the original controller.** On 224 later drops under paired blade responses, the new learner reached exactly the six powered pairs already reached with lateral steering alone. It missed two of the original controller's eight pairs. With the earlier drift signal suppressed throughout practice and play, the alternative reached nine. The update redistributed joint motion thousands of times and restored some third-contact speed. The ball gained less than half a millimeter of simultaneous clearance at that contact.

[Protocol](PROTOCOL.md) · [Pilot and practice](PRACTICE.md) · [Comparison plan](TRANSFER.md) · [Results](summary.json)

## How the controller allocates movement

At stationary Ready, the derivative of blade height with respect to shoulder, elbow and wrist pitch is about −4.94, −5.40 and −4.15 mm per degree in the [prior geometry](../../scripts/continual/blade_learning.py). Exchanging one commanded count from elbow to wrist leaves their sum unchanged and would raise the face about 0.11 mm under an ideal rigid response. Measured motion may differ with delays, flex and unequal actuator responses.

[CL2056](../cl2056_steer_flight/README.md) adjusts the apparent center of joint feedback using lateral motion in the current camera view and deflections measured on earlier attempts. The new [controller](../../scripts/continual/lift_space62.py) takes the original requested change at the current state. Two learned outputs redistribute counts from elbow to wrist and shoulder to wrist, in that order, with signed changes capped at four and clipped to the remaining room for both participating joints. Every action is still bounded by the CL1992 limits of 34 counts from Ready, eight per read and four counts of change in rate. Only the pitch sum on the current request is preserved. Later actions react to the actual references and measured pitches.

* **Ordinary** is CL2039 unconditional with CL1992 updates. **Lateral** adds learned CL2056 steering. **Learned** adds redistribution. All use the same unmodified CL1965 paired cue, with no empty-view correction or action before activation.
* **Current** learns a separate redistribution with earlier drift suppressed in both steering and redistribution. **Zero** applies the same suppression to Learned. Both allow the ordinary CL1992 updates. **Frozen** also disables those updates on the learned controller.
* **First** freezes only the added drift after the first usable observation. **Reversed** negates its value for both steering and redistribution. Each of the eight roles has its own history. No data pass between paired installations.

For practice, compare CL1938 tool 1 to another of 0, 2 and 3 on the same drop and signed actuator response. The two tool modes can change a continuing rally even with unchanged commands, as in [CL2058](../cl2058_desk_law/PROTOCOL.md). Each tool gets an independent first example with the ordinary controller, then six later releases from the same history. Use the paired cue from public marks while stationary and a faster noisy, delayed projection after activation. Use rank selection on the same 160 batches for each role, 64 later trials for 20 proposals, mean and baseline. This gives 225,280 simulated trajectories with reuse per role. Retain the final mean in each case. No gradients or acting-time search.

The 128 practice pairs supplied 238/256 initial drift measurements and 1480/1,536 later activations. The 32 screen pairs supplied 64/64 measurements and 370/384 activations. Faster screen projection on all 384 releases gave the following openings / pairs / triples.

| Role | Openings | Pairs | Triples | Pairs at 50 mm |
|---|---|---|---|---|
| Ordinary | 172 | 24 | 6 | 16 |
| Lateral | 152 | 20 | 4 | 12 |
| Current | 164 | 21 | 3 | 14 |
| Learned | 163 | 21 | 4 | 13 |
| Zero | 165 | 21 | 4 | 15 |
| Reverse | 155 | 20 | 3 | 14 |

## Full chronological play

The paired cameras respond to each movement until expiry. Starting at physical encounter two, count consecutive contacts with face speed above 50 mm/s upward and simultaneous vertical rise and clearance above the moving face of at least 45 mm. Stop at the first failed contact. The second threshold raises both required distances to 50 mm. Each contact uses the moving face normal and a 26 mm allowance. Simulated free drops only. The paired onset can fire during a hold and cannot authorize a movement.

**Offers 2–8** retain 224 attempts per role on fresh paired tools and 56 per fitted arm. Each cell reports openings / pairs / triples and then pairs at 50 mm.

| Role | Nominal | Fresh | Faster | Slower |
|---|---|---|---|---|
| Ordinary | 28 / 6 / 0 · 5 | 85 / 8 / 0 · 6 | 24 / 7 / 0 · 6 | 28 / 10 / 2 · 9 |
| Lateral | 29 / 7 / 0 · 7 | 79 / 6 / 1 · 5 | 29 / 7 / 0 · 4 | 28 / 9 / 0 · 6 |
| Current | 29 / 7 / 1 · 6 | 81 / 9 / 1 · 6 | 27 / 6 / 0 · 5 | 30 / 10 / 0 · 9 |
| Learned | 28 / 8 / 0 · 5 | 78 / 6 / 1 · 4 | 26 / 6 / 0 · 6 | 28 / 9 / 1 · 6 |
| Frozen | 28 / 9 / 1 · 8 | 85 / 6 / 1 · 5 | 26 / 6 / 0 · 5 | 29 / 8 / 1 · 7 |
| First | 29 / 9 / 0 · 5 | 80 / 7 / 1 · 3 | 26 / 6 / 0 · 5 | 28 / 9 / 2 · 8 |
| Zero | 29 / 7 / 1 · 6 | 79 / 7 / 1 · 6 | 25 / 7 / 0 · 4 | 29 / 9 / 0 · 9 |
| Reversed | 24 / 6 / 0 · 5 | 76 / 3 / 0 · 2 | 21 / 4 / 0 · 3 | 27 / 7 / 1 · 5 |

**All offers** include the first release of each new history for 256 attempts per role on fresh paired tools and 64 per fitted arm.

| Role | Nominal | Fresh | Faster | Slower |
|---|---|---|---|---|
| Ordinary | 36 / 7 / 0 · 5 | 94 / 8 / 0 · 6 | 29 / 7 / 0 · 6 | 36 / 11 / 2 · 9 |
| Lateral | 36 / 8 / 0 · 7 | 87 / 6 / 1 · 5 | 34 / 7 / 0 · 4 | 36 / 10 / 0 · 6 |
| Current | 37 / 8 / 1 · 6 | 89 / 9 / 1 · 6 | 32 / 6 / 0 · 5 | 38 / 11 / 0 · 9 |
| Learned | 36 / 9 / 0 · 6 | 86 / 6 / 1 · 4 | 31 / 6 / 0 · 6 | 36 / 10 / 1 · 6 |
| Frozen | 36 / 10 / 1 · 9 | 93 / 6 / 1 · 5 | 31 / 6 / 0 · 5 | 37 / 9 / 1 · 7 |
| First | 37 / 10 / 0 · 6 | 88 / 7 / 1 · 3 | 31 / 6 / 0 · 5 | 36 / 10 / 2 · 8 |
| Zero | 37 / 8 / 1 · 7 | 87 / 7 / 1 · 6 | 30 / 7 / 0 · 4 | 37 / 10 / 0 · 9 |
| Reversed | 32 / 7 / 0 · 6 | 84 / 3 / 0 · 2 | 26 / 4 / 0 · 3 | 35 / 8 / 1 · 5 |

## Changing only the tool

Take the same 112 fresh later releases under two flex assumptions. Count pairs on each tool, pairs on both and the number of releases where one tool yielded a pair and the other did not.

| Role | Tool 1 | Other tool | Both | Only one | Both at 50 mm |
|---|---|---|---|---|---|
| Ordinary | 6 | 2 | 2 | 4 | 0 |
| Lateral | 5 | 1 | 1 | 4 | 0 |
| Current | 6 | 3 | 3 | 3 | 1 |
| Learned | 5 | 1 | 1 | 4 | 1 |
| Frozen | 5 | 1 | 1 | 4 | 1 |
| First | 6 | 1 | 1 | 5 | 0 |
| Zero | 6 | 1 | 1 | 5 | 1 |
| Reversed | 3 | 0 | 0 | 3 | 0 |

## Impact and movement

In each panel, compare shared physical impacts while all four controllers were still active. Each cell gives mean upward speed in mm/s, radius in mm and simultaneous height in mm.

| Panel | Encounter | Shared later offers | Ordinary | Lateral | Current | Learned |
|---|---|---|---|---|---|---|
| Nominal | 2 | 44 | 239.0 / 25.7 / 52.5 | 231.0 / 24.6 / 52.0 | 221.7 / 25.1 / 52.5 | 238.2 / 25.0 / 51.5 |
| Nominal | 3 | 35 | 87.3 / 32.9 / 27.4 | 23.5 / 25.1 / 26.7 | 61.5 / 30.4 / 27.6 | 30.0 / 26.0 / 26.2 |
| Fresh | 2 | 195 | 243.6 / 29.9 / 43.3 | 222.5 / 29.3 / 42.1 | 237.4 / 29.4 / 43.7 | 226.8 / 29.7 / 42.2 |
| Fresh | 3 | 133 | 53.4 / 39.7 / 18.3 | 34.9 / 32.7 / 17.2 | 46.0 / 38.5 / 17.9 | 42.6 / 33.6 / 17.6 |
| Faster | 2 | 43 | 240.7 / 24.7 / 49.4 | 235.4 / 23.9 / 50.8 | 219.3 / 24.3 / 49.7 | 239.2 / 24.4 / 50.3 |
| Faster | 3 | 32 | 90.7 / 30.4 / 27.0 | 14.7 / 22.8 / 25.3 | 54.6 / 27.7 / 25.5 | 24.7 / 23.5 / 25.5 |
| Slower | 2 | 45 | 232.8 / 26.2 / 54.3 | 231.6 / 25.2 / 52.6 | 216.9 / 25.2 / 54.1 | 235.4 / 25.6 / 52.3 |
| Slower | 3 | 36 | 102.3 / 31.4 / 29.9 | 26.7 / 26.8 / 26.7 | 57.9 / 29.7 / 28.8 | 32.2 / 26.3 / 27.1 |

The next table uses all later offers, including waits. Each value shows Learned / Lateral / Ordinary. Held travel measures motion over the 500 ms after holding the reference steady.

| Panel | Rapid turns/s | Jerk per speed in 1/s² | Held travel in counts |
|---|---|---|---|
| Nominal | 3.40 / 3.35 / 3.59 | 349.70 / 350.60 / 369.14 | 5.11 / 4.64 / 8.25 |
| Fresh | 2.63 / 2.60 / 3.33 | 348.51 / 347.02 / 380.05 | 9.61 / 6.52 / 8.36 |
| Faster | 3.34 / 3.24 / 3.35 | 343.12 / 344.49 / 373.27 | 6.15 / 5.02 / 7.20 |
| Slower | 3.13 / 3.06 / 3.55 | 350.55 / 346.18 / 378.76 | 5.33 / 4.40 / 7.65 |

## Room for corrective movement

On active later reads, count room for at least one count from elbow or shoulder to wrist, the reverse direction and any actual change. Rate, acceleration and edge count reads with at least one joint at the corresponding limit.

| Panel | Active reads | To wrist | From wrist | Changed | Rate | Acceleration | Edge |
|---|---|---|---|---|---|---|---|
| Nominal | 1396 | 928 | 186 | 586 | 348 | 878 | 655 |
| Fresh | 5620 | 2668 | 3062 | 3716 | 1360 | 3280 | 2622 |
| Faster | 1369 | 890 | 183 | 575 | 331 | 851 | 654 |
| Slower | 1399 | 914 | 194 | 605 | 350 | 861 | 648 |

## What changed across drops?

On fresh tool pairs each role activated on 250 of 256 offers, including 218 of 224 later offers, without a late start. Learned carried a positive drift estimate on 84 and a negative estimate on 140 later offers. The first update yielded one pair in 32 second attempts, like Ordinary. On offers 5–8 it reached three in 128 vs five Ordinary. Across all later offers it gained no pair vs Ordinary, displaced two and gained a triple. Against Lateral it changed measured pitch before the comparison's second contact on 188 attempts, yet no pair changed hands.

Reversed yielded three pairs. Learned gained four and displaced one against Reversed, retaining one net gain after deleting the most favorable pair of installations. But Zero and First each reached seven pairs, Current reached nine, and Learned increased post-command travel by 15% over Ordinary. There is no evidence here of a sustained advantage over keeping the new drift channel inactive. Current retained ordinary between-attempt learning. Its one extra pair over Ordinary cannot survive removal of its strongest installation, and it lost four openings.

All 5,620 active later reads by Learned matched the unmodified command total at the same feedback state. It changed the joint allocation on 3,716 of those reads. Among 133 shared third encounters the change from Lateral to Learned raised average lift by 7.6 mm/s and simultaneous height by 0.38 mm. Both remained below Ordinary, even though the ball landed an average of 6.1 mm closer to the center than with Ordinary. By three reads after the first command difference, measured totals already diverged on 20 of 32 first attempts. Aggregate pitch conservation alone cannot ensure the same flight.

## What limited lift on the fitted nominal arm?

On the 56 later nominal offers, Learned gained three pairs and displaced one vs Ordinary. Removing the strongest single installation left a gain of zero. It gained one vs Lateral without displacing a pair, but lost one opening and two pairs at the higher threshold. Frozen and First each reached nine pairs. All 56 remembered drift values had the same sign. On 35 common third impacts, mean lift recovered from 23.5 mm/s with Lateral to 30.0 mm/s with Learned, still well below Ordinary at 87.3. Mean simultaneous height fell from 26.7 to 26.2 mm.

**How much could a local exchange add?** The historical rigid tangent gives about 0.11 mm for elbow to wrist and 0.069 mm for shoulder to wrist per ideal count transfer. With both exchanges at four counts, the local change in requested height at Ready is at most 0.714 mm per read, equivalent to 21.4 mm/s at 30 Hz. This calculation applies to one linearized command. Realized speeds depend on tracking, feedback, pose, contact position and flex. The calculation cannot rule out larger changes in closed loop.

**How long did the pitch sum stay equal?** The [follow-up check](PROPAGATION.md) compared the two trajectories at identical times. Learned and Lateral started with the same underlying motor. All eight first nominal attempts preserved the total at their first movement difference. Three reads later, the measured sums differed on all eight. At the last shared read before encounter two the mean absolute difference was 4.25 counts. On later attempts they already had different histories. At the last common read before a third encounter on those attempts, measured sums differed in 33/36 cases by an average of 7.89 counts over all 36. The local constraint leaves the subsequent trajectory free to move.

Nominal Learned reached at least the Ordinary number of pairs, triggering the two additional signed actuator tests. Each fitted panel had 54 activations in 64 offers and no late activations. On later offers with the faster opening, Learned gained two pairs against Ordinary and displaced three. With the slower opening, it gained 0 and displaced 1 (9 vs 10 pairs). Omitting the strongest setting gave −3 and -1 respectively. These are alternative assumptions applied to the same fitted releases. The result does not support further practice of this local correction. A larger change would test complete learned movements on mechanically varied free drops, with earlier optical and joint measurements used to maintain a sustained rhythm.

## When did the ball come back?

The [timing supplement](TIMING.md) retains only paths where both tools reached the relevant encounter under Ordinary, Lateral, Current and Learned. The base is 112 later release pairs. Compare Learned on the alternate tool against tool 1. Average signed time gives negative values when the alternate tool encountered the ball earlier. The last column counts paths where at least one reference differed before the earlier encounter.

| Encounter | Pairs retained | Signed time, ms | Mean absolute speed difference, mm/s | Over 33⅓ ms apart | Prior command changed |
|---|---|---|---|---|---|
| Second | 97 | +3.2 | 39.2 | 0 | 41 |
| Third | 66 | −14.7 | 67.6 | 0 | 55 |
| Fourth | 39 | −16.2 | 51.0 | 4 | 35 |

At the second encounter, average lift on the alternate tool was 38.8 mm/s lower and simultaneous height was 5.1 mm lower. At the third, average lift was 26.4 mm/s higher while simultaneous height remained 2.6 mm lower. This helps explain why optimizing upward speed alone can miss the objective. [All four controls](timing.json) reacted to changed perspectives and histories. These conditional comparisons include differences in motor responses and survival. They do not identify an effect of flex at fixed movement, or which response applies to the actual arm.

## Reproduce and inspect

Use the CL2049 environment with prior studies and [CL2056](../cl2056_steer_flight/README.md) available. From the repository root verify [file hashes](files.sha256) and run the ten [tests](../../tests/test_lift_space62.py).

```sh
bash artifacts/cl2062_lift_space/reproduce.sh --check
```

For a new recording use a separate copy with only Markdown and shell files retained in this artifact directory. Omit `--check`. Timings vary. [Full comparison](../../scripts/continual/lift_space62_transfer.py) · [Reissue and scoring](../../scripts/continual/lift_space62_report.py)

In the summary, score arrays give the total credited hits followed by counts reaching 1, 2, 3, 4 and 8. Paired tool arrays begin with one. Movement arrays give speed, jerk, jerk per speed and rapid turns/s. Shared contacts list lift, radius and simultaneous clearance. Pitch differences give reference then rounded measurement. Timed work covers the practice banks, pilot, training, screening, simulation and public reissue. It excludes builds, tests, inspection and the two-release smoke run.

Public history reissue verified 215,040 calls on 3,304 distinct simulated trajectories. Recorded work including the timing supplement used 726.70 CPU seconds. All controls and learned movements were tested in simulation only.
