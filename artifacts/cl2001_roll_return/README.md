# CL2001 · Remembering vertical when the camera moves

**Earlier visible drops improved the next powered runs in simulation.** Across 32 visits to a previously seen camera, the learner made **56 powered returns vs 42** with no tilt estimate and **48** assuming a level camera. At 50 mm the comparison was 53 vs 40 and 45. Mean measured rapid reversals increased from 6.64 and 7.08 to **7.78/s**. That fails the [predeclared motion criterion](PROTOCOL.md). Keep the observer for simulation. This is no evidence of safe or effective physical operation.

[Schedule](HELD.md) · [Inputs](held.sha256) · [Public readout](READOUT.md) · [Paired records](held.json.gz) · [Results](results.csv) · [Full audit](summary.json) · [Reproduction](reproduce.sh)

## What changed

Each of eight simulated setups received six offers, two at camera A, two at B and two back at A. The learner had no camera labels or change signals. A public image of the empty paddle and textured wall selected the gravity readings for that view. The first four setups kept the wall while moving the camera. The remaining four changed both. The grip changed sign with B and returned at 1.5° in place of 2.5°. The current paddle silhouette and remembered direction of gravity therefore matter separately. The side and moving wrist cameras delivered MJPG images with exposure integration and irregular timestamps. The simulated hand released the ball. This test contains no suspended controls, and the optical cue cannot authorize motion.

All methods used the [CL1992 motor](../cl1992_edge_return/README.md) with the same [CL1981](../cl1981_speed_curve/README.md) speed and response learning. A fresh rendering followed each simulated action. Each method learned from its own history. Zero withholds tilt. Level assumes a level camera. Prior uses only completed [gravity lessons](../cl1998_descent_reference/README.md) from the matched view. Live also makes a provisional tilt estimate if available at onset, shrunk toward zero. Rotated additionally corrects apparent sideways position and speed using the recovered roll. These comparisons isolate how the motor uses orientation while other feedback remains enabled. They do not compare the entire motor against frozen learning.

## Every offer counts

Count consecutive powered returns starting at physical contact two. Require upward face speed above 50 mm/s and at least 45 mm rise before expiry, then regrade at 50 mm. Each cell below gives totals at 45 / 50 mm. A1 and B1 introduce a camera. Repeats combine offers 2, 4 and 6. The first return to A is offer 5. The 32 revisits combine repeats and the first return.

| Method | A1 /8 | B1 /8 | Repeats /24 | Return to A /8 | Revisits /32 | All /48 |
|---|---:|---:|---:|---:|---:|---:|
| Zero | 9 / 8 | 13 / 12 | 32 / 30 | 10 / 10 | 42 / 40 | 64 / 60 |
| Level | 9 / 9 | 9 / 8 | 38 / 35 | 10 / 10 | 48 / 45 | 66 / 62 |
| Prior | 9 / 8 | 14 / 13 | 45 / 42 | 11 / 11 | 56 / 53 | 79 / 74 |
| Live | 10 / 8 | 15 / 14 | 44 / 41 | 11 / 11 | 55 / 52 | 80 / 74 |
| Rotated | 10 / 8 | 14 / 13 | 42 / 40 | 12 / 12 | 54 / 52 | 78 / 73 |

On B1 the prior supplied zero tilt in every setup. Its one extra return over Zero reflects a difference in earlier experience. Of 16 new views, Live obtained 13 provisional readings. Mean absolute tilt error with missing estimates scored as zero tilt was 1.48° vs 2.50° for Prior. It added two returns at 45 mm and one at 50 mm, with three offers better and one worse at 45 mm. On the first eight attempts alone the 50 mm gain vanished. Rotating the lateral terms reduced totals by two and one vs Live, reversing the [pilot](pilot.json.gz) advantage of 11 vs 7 at 45 mm.

Each method registered all blades, activated on the same 46 offers and started before the first physical contact. Median lead was 58 ms. Both waits were the initial historical A exposures. All 48 completed trajectories per method supported gravity updates, including those two waits. Guarded response memory changed 45 times. Every method assigned all 48 views to the intended public slots. Prior recovered all 32 revisit tilt signs with mean absolute error **0.134°**, maximum 0.795°, vs 2.00° for Zero and 4.64° for Level. Its mean error on returning to A was 0.093°. Stable texture and simulated visibility favor this result.

| All 48 | Physical contacts | Powered opening | Pair | Triple | Four | Best | Expired / horizon |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero | 172 | 42 | 16 | 4 | 2 | 4 | 45 / 1 |
| Level | 238 | 40 | 16 | 7 | 3 | 4 | 43 / 3 |
| Prior | 224 | 42 | 19 | 10 | 6 | 5 | 40 / 6 |
| Live | 235 | 43 | 22 | 10 | 4 | 5 | 39 / 7 |
| Rotated | 237 | 43 | 21 | 10 | 3 | 5 | 39 / 7 |

Each offer physically reached contact two. No powered initial contact. Median run one in every method, none reached eight. The expiry count describes loss of the public cue at any point during the two seconds. A previous short rise or disk miss may have already ended the powered run.

## Where the gain came from

On revisits, Prior gained five pairs and displaced two vs Zero. It gained seven triples and displaced one. Openings were identical. Ten offers improved, three worsened and 19 tied. Against Level, Prior gained two openings and lost one, gained four pairs and lost one, gained three triples and lost two. Seven offers improved, six worsened and 19 tied. In both comparisons four setups improved and one worsened. Removing the most favorable whole setup for each comparison left gains of eight and four powered returns respectively, seven and three at 50 mm.

| Revisit gains by setup | Weak | Lively | Nonlinear | Delayed | Historical | Lively | Nonlinear | Slow weak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prior minus Zero | 0 | +3 | +6 | 0 | +1 | −1 | +5 | 0 |
| Prior minus Level | −1 | +1 | +2 | 0 | +2 | 0 | +4 | 0 |

The two nonlinear setups accounted for 11 of the 14 additional returns over Zero. **Neither weak setup made a pair under any method.** The first lost return on the 32 revisits was a disk miss 18 times for Zero and seven for Prior. Prior also had 13 short rises, eleven slow contacts and a wait. Level had eight disk misses, 15 short rises, eight slow contacts and one wait. These failures occur at different stages of each run. On the first return to A alone the single added return over Zero came from one setup. Stronger retention evidence needs a control which forgets A on the switch while keeping its learned rate response.

## Motion

The two-second means include both waits. Entries are issued / measured across all five axes. The last column gives simulated blade center travel in mm during a half-second hold after activity, mean / maximum over the 46 activations.

| Method | RMS speed rad/s | RMS jerk rad/s³ | Jerk per speed s⁻² | Reversals/s | Held travel mm |
|---|---:|---:|---:|---:|---:|
| Zero | .235 / .182 | 153 / 100 | 624 / 518 | 6.78 / 6.76 | 10.30 / 40.68 |
| Level | .230 / .176 | 156 / 100 | 653 / 542 | 7.21 / 6.95 | 6.05 / 25.92 |
| Prior | .239 / .184 | 158 / 104 | 633 / 531 | 7.93 / 7.60 | 6.81 / 38.53 |
| Live | .237 / .182 | 158 / 103 | 639 / 534 | 7.93 / 7.57 | 6.38 / 40.73 |
| Rotated | .246 / .187 | 162 / 106 | 632 / 532 | 8.09 / 7.84 | 8.17 / 39.25 |

Over the 32 revisits Prior stayed active for 1,111 reads, Zero for 897 and Level for 1,098. On the 31 shared first half-seconds, measured reversals were 11.16, 11.55 and 10.77/s respectively at .283, .291 and .274 rad/s. On individual axes matched to Zero within 10% measured speed, Prior's measured jerk per speed was 609 vs 630 for shoulder (23), 459 vs 462 for elbow (28) and 476 vs 491 for wrist pitch (26). Against Level, wrist reversals rose from 2.75 to 3.17/s on 24 speed-matched offers. The early comparison cannot explain the later movement cost. A useful next test would limit late rate changes while keeping disk coverage and score reversals over shared activity as well as the whole horizon.

Against Zero, Prior changed targets on 22 revisits. On 19 the rounded encoder movement differed before Zero's second contact. Median lag from first changed command to changed encoder was two reads. All methods reached the simulated 34-count excursion limit. Replays checked eight counts per read and four counts of change in active increment. Pan and roll stayed fixed. No limits or settings on a physical arm were touched.

## Reproduction and scope

From the repository root run `bash artifacts/cl2001_roll_return/reproduce.sh --check`. The mechanical replay checks all 240 held episodes and 12 pilot episodes, their saved causal updates and active windows. One pilot also repeats the responsive rendering. All 63 combined tests passed. For regeneration use a separate checkout without the two CL2001 measurement archives, summary or results CSV, then run the same command without `--check`. The original schedule, pilot and player remain pinned.

CPU 3 with Python 3.12.14, NumPy 2.5.4 and OpenCV 4.12.0. Successful CPU times were 44.07 s pilot, 695.93 s held and 1.71 s scoring, total 741.71 s. An interrupted earlier held process left no result archive. Its unmeasured runtime, compilation outside timers, exploratory checks and tests are excluded. Timings and archive hashes change on reproduction. One Prior attempt exceeded 33.3 ms for at least one decision, maximum 35.9 ms. Across the five methods ten attempts exceeded this interval, maximum 75.2 ms. These wall times exclude rendering and are sensitive to scheduling. Simulation delivery did not absorb those overruns.

The player receives public image, encoder, reference and receipt evidence only. No backpropagation, hidden setup labels, hardware access, private records, changes to standard players or sealed evaluations. This is development evidence in eight simulated installations with two cameras. There is no validation of physical calibration, release safety, wrist-only control or transfer to a new skill.
