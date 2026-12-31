# CL2032 · Learning sideways drift from earlier rebounds

**More simulated triples on firmer rebounds, fewer pairs on weak ones.** On 480 later offers the new rule reached 75 consecutive triples versus 62 for [CL1992](../cl1992_edge_return/README.md). Nineteen gained and six lost. Each powered rebound had to reach 45 mm above contact while also clearing 45 mm from the moving blade. The gain held with a persistent 1.5° measurement error. On weak contact the pair count dropped from seven to three and neither controller made a triple.

The [locked comparison](COMPARE.md) passed for further development. The median stayed at one and no attempt reached eight. Keep the attended player unchanged. These are simulation results with paired camera observations and stationary Ready resets. There was no control of hardware, change to the launcher, or validation of real calibration and contact.

[Protocol](PROTOCOL.md) · [Public update](../../scripts/continual/lateral_memory32.py) · [Trial](../../scripts/continual/lateral_memory32_trial.py) · [Input lock](inputs.sha256) · [Summary](summary.json) · [Full comparisons](combined.json.gz)

## What changes after an earlier drop

The mechanical sensitivity in [CL2027](../cl2027_cycle_margin/README.md) motivated learning a small change in active pitch equilibrium. The controller sees none of that study's motions, starting conditions or physical state. The camera, gate, causal direct pitch rates, active rate bounds, pre-write encoder feedback, receipts, expiry and power updates are CL1992's. From stationary Ready each offered drop runs continuously for two seconds. There is no movement before engagement or assistance to the ball.

After the completed exchanges, take the second supported low found by CL1992 in public side-camera observations. For each side of that low, fit horizontal ball velocity from the idle image reference with at least three paired marks spanning at least 45 ms, between 12 and 145 ms away. Reject incomplete support, large residuals or invalid exchanges. Subtract 30% of incoming horizontal velocity from outgoing velocity. Divide by estimated vertical speed change from the same optical turn, express in count equivalents and limit the error to ±32. Correct by .46 of the error with a .15 decay term, both weighted by observed turn reliability. Limit the resulting memory to ±16 counts. On a later attempt share it across shoulder, elbow and wrist pitch in proportions .27, .27 and .46, reduced by CL1992 trust and weaker estimated rebound. Active steering still limits its own displacement. Limits on issued pitch commands remain ±34 counts, ±8 per read and ±4 active rate change at 30 Hz, with pan and roll held.

A [pilot](pilot-combined.json.gz) with 24 setups and 144 later offers selected this update over two alternatives. The more conservative wrist and shared impulse versions produced 35 and 34 simultaneous triples. The selected rule reached 37 versus 34 stock. This pilot was excluded from the results below.

## Fresh development releases

Each of 60 independent setups had five offers on each of two matched angle observations. One was the estimated idle angle and the other had ±1.5° added, fixed within a history. Every method received its own responses and observations. The first offer in each version was identical across methods. The remaining 480 include 16 waits and eight late activations on the new treatment. Each powered hit requires local upward surface speed over .05 m/s. Runs start at impact two and stop at the first failure before expiry. “Both” requires simultaneous absolute rise and gap along the moving blade normal, after subtracting 26 mm for contact geometry.

| Later offers | Both 45 mm openings | Pairs | Triples | Fours | Total | Both 50 mm triples | Both 50 mm total | Rise-only 45 mm triples |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Drift learning | 266 | 144 | 75 | 33 | 535 | 67 | 478 | 84 |
| CL1992 | 261 | 140 | 62 | 29 | 503 | 58 | 457 | 73 |
| First drift update only | 267 | 148 | 67 | 33 | 536 | 62 | 476 | 78 |
| Full impulse difference | 262 | 144 | 69 | 31 | 523 | 67 | 485 | 86 |
| Reversed displacement | 254 | 132 | 52 | 19 | 467 | 51 | 422 | 60 |
| Frozen from Ready | 250 | 132 | 54 | 21 | 465 | 53 | 423 | 59 |

**Triple gains survived omitting the single best setup.** Ten setups improved, three worsened and 47 tied. Net +13, +10 after deletion. Resampling the 60 paired histories 10,000 times, keeping matched angle copies together, gave a descriptive 95% interval of +3 to +25. Total +32, interval +2 to +65. Openings gained ten and lost five. Pairs gained 17 and lost 13. Both net opening and pair gains vanished after omitting their respective best setups. At 50 mm, 15 triples gained and six lost, interval for net 0 to +19.

Against the first drift update only, repeated drift learning gained 11 triples and lost three, interval 0 to +18, with **one fewer total** and four fewer pairs. Power learning continued on both. Against frozen, 28 triples gained and seven lost, and against reversal 28 gained and five lost. Subtracting the whole incoming speed change worked better on 50 mm total and rise-only 45 mm triples. Learning value depends on the endpoint.

| Observation and physical condition | Later offers | Drift triples | Stock triples | Drift total | Stock total |
|---|---:|---:|---:|---:|---:|
| [Ordinary angle](level-scores.json.gz) | 240 | 45 | 38 | 289 | 273 |
| [Angle error](error-scores.json.gz) | 240 | 30 | 24 | 246 | 230 |
| Lively | 80 | 28 | 23 | 169 | 150 |
| Nonlinear | 80 | 38 | 34 | 216 | 207 |
| Delayed | 80 | 9 | 5 | 79 | 76 |
| Slower nonlinear | 80 | 0 | 0 | 33 | 35 |
| Weak | 80 | 0 | 0 | 26 | 26 |
| Dissipative | 80 | 0 | 0 | 12 | 9 |

Both thresholds in this table are 45 mm. The first two rows partition the same offers as the final six. In the weak group, four extra openings offset four fewer pairs. By attempt across both camera conditions, drift totals were 114, 130, 136, 143 and 126 versus 114, 128, 131, 130 and 114.

## How much evidence arrives

Across all 600 offers, 578 activated. The camera delivered 40,102 frames, of which the trace retained 15,530 horizontal marks. The archived field `side` holds these timestamp and position pairs. The optical guard provided 574 readings and the drift estimator obtained 528 usable second-turn signals, 107 on the first 120 offers. Of 480 earlier drops with another offer following, 425 had a signal. The next 480 offers used at least one prior observation 459 times, at least two 321 times and a nonzero extra offset 397 times. There were 2,537 distinct fresh simulated episodes for 3,600 method and offer combinations after sharing identical current actors within each offer.

[Separate scoring](signal.json.gz) compared estimated and simulated lateral velocities offline. The 528 signals used a median of eight horizontal marks and appeared a median of 40.5 ms after contact, with 10th and 90th percentiles 39.8 and 54.2 ms. None was within 35 ms of the actual hit. The update waits until the drop ends. Measured change of sideways velocity matched the sign of the simulated change in 508 cases. Median absolute error was 6.7 mm/s. This high fidelity depends on the camera model. Paired proxy cues following the rendered idle exposure omit real detector and hand failures.

## Does learning reach the arm?

On the 120 second offers where previous power feedback was identical, 77 rounded command tapes changed against stock. Of these, 64 changed before the earlier second contact and 61 had different rounded encoder feedback before it. Across all later offers 331 tapes changed, including 295 before the earlier second contact and 282 with changed feedback before then. The median delay from first change in target to first changed feedback was three reads.

| Measured movement, 480 offers | Speed rad/s | Jerk rad/s³ | Jerk per speed s⁻² | Rapid turns/s |
|---|---:|---:|---:|---:|
| Drift learning | .169 | 87.4 | 489.6 | 6.39 |
| CL1992 | .170 | 87.6 | 490.8 | 6.20 |
| First update only | .169 | 87.6 | 493.4 | 6.34 |
| Frozen | .177 | 97.8 | 531.0 | 7.51 |

Measured rapid turns rose about 3%. Issued jerk per speed was 646 vs 644 s⁻² and rapid turns 6.77 vs 6.61/s. During 500 ms holding the final reference on activated offers the mean face travel at ordinary angle was 5.30 vs 5.84 mm, maximum 36.78 vs 35.87. Under angle error means were 5.63 vs 6.42 mm, maxima 35.26 vs 35.52. The angle reports include per-joint movement and comparisons of early matched-speed measurements. Every recorded trajectory and memory update was independently reissued or recomputed for scoring. This exercise did not measure physical stopping or imply motion safety.

## Reproduction

From the repository root, `bash artifacts/cl2032_drift_memory/reproduce.sh --check` verifies both manifests and the [tests](../../tests/test_lateral_memory32.py). For regeneration retain Markdown and shell files in this directory with all previous dependencies, in an isolated checkout without this study's generated outputs. Run the same shell script without arguments. Archives and runtime hashes may vary. Completed pilot, fresh histories and reports used 203.16 CPU seconds on CPU 3 excluding tests, interactive inspection and incomplete report attempts. No real, launcher or protected evaluation changes.
