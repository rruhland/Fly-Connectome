# CL1654 · Where did the arm updates matter?

[Protocol](PROTOCOL.md) · [Observer and action audit](../../scripts/continual/response_consequence.py) · [Results](results.json.gz) · [Supplementary movement check](../../scripts/continual/response_consequence_motion.py) · [Motion](motion.json) · [Tests](../../tests/test_response_consequence.py) · [Hashes](files.sha256)

**Earlier drops improved the forecast and changed the movement well before contact two. All 21 second contacts already scored.** The useful distinction was at contact three. Carry, reset and fixed reached it on the same 11 releases. Only 165219 scored the pair. Nine of carry's ten failed third contacts already cleared the upward speed threshold. All ten fell short of the required rise.

These are the [CL1652](../cl1652_gap_transfer/PROTOCOL.md) simulated trajectories. Four installations each had six releases and one held control. The audit was designed after the score tie was known. No new play, controller changes or physical inference.

## Isolate the estimate on the same movement

On each player's recorded history, fit three parallel eight-tap joint observers from the identical pitch writes and rounded encoder receipts. Carry learns across the session, reset learns within each offer, fixed retains the initial CL952 table prior. Predict each next change before updating. Keep prior commands, camera evidence, current optical phase and all limits fixed. Compare the command each observer would issue now. Never feed an alternative command into the next comparison. Each player's own estimate and final rate reproduced throughout. Measured pose and contacts enter grading only.

Mean absolute error in encoder counts for consecutive active reads, averaged across intervals and joints. The first five are per activation. The pre-contact row requires an observed second impact.

| Movement and interval | Intervals | Carry | Reset | Fixed |
|---|---:|---:|---:|---:|
| Carry, first five | 110 | .665 | 1.079 | 1.232 |
| Carry, before second contact | 189 | .727 | 1.235 | 1.881 |
| Carry, all | 530 | .691 | .965 | 1.678 |
| Reset, all | 536 | .709 | .985 | 1.739 |
| Fixed, all | 531 | .712 | .994 | 1.852 |

On 552 carry decisions, changing only prior experience (carry vs reset) changed 1,320 of 1,656 continuous pitch requests. Rounding left 556 differences. Speed limits left 237, the first acceleration limit 160, transition blending and limits 128, travel 118, braking 110 and the image-age cap 110. Those 110 components occupied 76 writes. Each stage is evaluated on identical current positions and preceding rates.

For a bound on what better estimation alone could change, supply both extrema of the motor's clipped body input on each axis. At a given read the request is affine in that input. Rounding, clipping and the nonnegative blend preserve monotonicity. Equal endpoints certify the same issued increment throughout the input range. Different endpoints show possible variation, without establishing a physically attainable estimate or a better outcome.

| Carry prefix | Writes | Carry vs reset | Reset vs fixed | Carry vs fixed | Any possible body value |
|---|---:|---:|---:|---:|---:|
| All active | 552 | 76 | 124 | 152 | 253 |
| At least 100 ms before contact two | 149 | 44 | 34 | 57 | 86 |
| After two, at least 100 ms before three | 36 | 4 | 11 | 11 | 21 |

Earlier drops changed 72 joint increments on those 44 early writes by 4.22 counts on average. In the later window they changed five increments by **one count each** across 165202, 165205, 165213 and 165229. On the reset and fixed players' own prefixes the prior changed four and three later writes respectively. Reaching the limit of the body channel could change 21 of 36 later writes on carry, spread over ten of the 11 releases. The 100 ms interval measures lead at the command read, without asserting delivery by impact.

## What reached the ball in the active histories?

Carry and reset had identical first offers. On each second offer their preparations, observations and encoders matched through the first different pitch increment. On 165202 at 200 ms carry issued (8,5,8) versus reset (8,8,8) in counts. The resulting second rises were 77.13 and 76.08 mm. First differences on 165211, 165220 and 165229 came at 167, 167 and 200 ms. Other differing comparisons can include earlier consequences carried through subsequent preparation and images.

Carry vs reset changed pitch rates on 18 releases. Of 21 shared second impacts, 17 followed a first changed rate by at least 238 ms. Among these 17, median peak absolute pitch-joint separation before impact was .974°. Median absolute changes in upward speed, contact radius and rise were 14.74 mm/s, 1.65 mm and 3.65 mm. At eight third impacts following rate changes those medians were 46.81 mm/s, 5.84 mm and 4.13 mm. These are complete branch differences. The controlled single-read comparisons above cannot grade a motor outcome independently.

Releases 165214 and 165215 had no active choice. Release 165211 activated but had no second impact. Ten additional releases ended with just two recorded contacts. All recorded second and third contacts were before expiry. Count consecutive lifts starting at contact two with upward speed above 50 mm/s and subsequent rise at least 45 mm. All three observers scored 22, with no displaced wins. Carry's minimum second rise was 45.95 mm. Its closest failed third, 165212, reached 41.30 mm vs 34.39 reset and 26.62 fixed despite 192 mm/s upward on carry. Rescoring at 40 mm gives 23/22/22 from that one extra pair. At 50 mm carry loses 165221 and 165233 relative to both controls, giving 19/21/21.

## Supplementary smoothness check

After the main audit, recompute CL1652's rapid turns by joint and installation. Use the read before activation through the last common active read, or each full activation. A rapid turn is a reversal within three intervals of a preceding reversal on that joint, counting speeds above 3°/s in magnitude. The four-player intersection also includes the old vision comparator. The three-player intersection isolates the memory comparison over a longer clock. Speed and jerk per speed below are medians across activations on the latter window.

| Memory | Rapid measured turns, four / three / full | By setup on three | By joint on three¹ | Issued rapid on three | Measured °/s | Jerk per speed s⁻² |
|---|---:|---|---|---:|---:|---:|
| Carry | 6 / 16 / 16 | 6, 2, 3, 5 | 0, 8, 5, 1, 2 | 51 | 16.76 | 543 |
| Reset | 16 / 23 / 23 | 11, 2, 4, 6 | 0, 9, 9, 2, 3 | 51 | 17.63 | 520 |
| Fixed | 12 / 25 / 26 | 10, 4, 6, 5 | 0, 8, 11, 2, 4 | 58 | 18.11 | 510 |

¹ Pan, shoulder, elbow, wrist and roll. The four- and three-player intersections contain 325 and 544 intervals. Carry reduced rapid measured turns vs reset on eight activations, increased them on four and tied ten. It reduced them vs fixed on ten, increased them on three and tied nine. Much of the reduction came from the elbow. Lower speed and higher normalized jerk limit any broad smoothness claim.

**Next test.** Preserve the second-contact wins. Test whether a bounded action chosen before the second impact can change the next departure enough to produce a reachable third contact and a sustained rise. Check existing pair retention and smoothness at comparable speed. The present predictor already affects early commands. Its prior experience exerts little influence in the later opportunity.

## Reproduce

Single-core CPU was 2.33 s for the primary audit, 1.69 s for the supplement and 1.27 s for five passing tests. Scripts open outputs exclusively. Regenerate in a copy retaining the protocol but without the generated results. Embedded timings vary. Verify the original hashes before regeneration.

```sh
export PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --check artifacts/cl1654_response_consequence/files.sha256
.venv/bin/python -m scripts.continual.response_consequence
.venv/bin/python -m scripts.continual.response_consequence_motion
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_response_consequence.py
```
