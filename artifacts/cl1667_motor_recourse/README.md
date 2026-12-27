# CL1667 · Learn what the first movement leaves available

**A different learned opening kept all 22 prior powered hits and added two.** The later decision matched the opening-only player on every active drop. Freezing the response earned two more hits than updating it but displaced a previously successful drop. Keep the opening as a candidate. [Fresh gentle releases](../cl1668_gentle_return/README.md) and [timing sensitivity](../cl1671_drop_timing/README.md) test its limits.

[Protocol](PROTOCOL.md) · [Active follow-up](ACTIVE.md) · [Practice](../../scripts/continual/motor_recourse.py) · [Value tables](fit.json.gz) · [Screen](../../scripts/continual/motor_recourse_screen.py) · [Film results](screen.json) · [Online readout](../../scripts/continual/motor_recourse.cjs) · [Play](../../scripts/continual/motor_recourse_play.py) · [Audit](../../scripts/continual/motor_recourse_score.py) · [Results](results.json) · [Tests](../../tests/test_motor_recourse.py)

## Credit before the next observation

A single scalar return for a whole policy conflates an opening that leaves many good continuations with the specific continuation chosen. Here, estimate their values separately. Keep the CL1600 direct pitch motor and public response learning. Perturb its rates using smoothly weighted random coefficients on either side of the first public forecast revision. Include unmodified rates on both sides. Keep all three pitch rates recomputed from public feedback on each read, with the existing rate, acceleration, travel, stopping-room, image-age and permission limits. There is no action rollout or teacher at play time.

In practice only, evaluate 21 openings × 101 continuations on each of 56 CL1502, CL1508 and CL1519 records and two responses, 237,552 simulations. Use the incoming body history from the unmodified motor and update each candidate inside the drop. Share credit between arms with .68 mean plus .32 worse response, rewarding powered hits and margins, penalizing displaced hits and acceleration. All candidate branches inherit the recorded image and stop streams, which is an approximation. Weight later examples by public launch speed, horizon, initial pitch trim, estimated response, revised horizon and rebound ratio, and available lateral position and secant. Hold out every occurrence of the same launch seed together when estimating which continuation would be available after each opening. Split the backup equally between that action's realized value and its estimated value on other examples.

At activation choose the highest weighted opening value using only the four earlier cues. On revision choose a continuation conditioned on the actual opening and new cues. Rate weights and value tables are acquired in practice. The table-derived arm response updates within and across offers with quantized encoder displacements. The value tables themselves stay frozen. A commitment control chooses the entire combination from the earlier cues. Reset restarts the body fit on each offer. Fixed leaves the initial response throughout. These are supervised activation histories in development simulation.

## Paired comparisons

CL1555 reuses 24 launches under two laws and two response assignments. These 96 records are correlated. The new motor scored 86 vs 83, gaining six and losing three. Pairs increased from 13 to 18 while first scores fell from 70 to 68. The compound law with original arm lost one hit. Commitment scored 85, opening alone 86, follow-up alone 85, reset 80 and fixed 73. No irreversible selection from this screen.

CL1652 has four setups with six drops and one hold each, interrupted side vision and changing material. Reuse the [CL1658](../cl1658_departure_motion/README.md) carrier, with CL1649 single-gap vision. Score consecutive powered contacts starting at physical contact two, strictly before expiry with >50 mm/s lift and ≥45 mm rise. All 120 paired release counts from fixed films matched their coupled runs. That agreement concerns scores only. Commitment and follow-up alone were film controls only.

| Coupled player | Hits | ≥1 / ≥2 / ≥3 | .62 / .78 | First-offer hits | Rapid turns shared / all | Peak travel after stop |
|---|---:|---:|---:|---:|---:|---:|
| CL1652 carry | 22 | 21 / 1 / 0 | 12 / 10 | 5 | 15 / 16 | 1.96° |
| Rate carrier | 22 | 21 / 1 / 0 | 12 / 10 | 4 | 9 / 9 | 2.32° |
| Flexible | 24 | 21 / 3 / 0 | 12 / 12 | 4 | 9 / 11 | 2.51° |
| Opening only | 24 | 21 / 3 / 0 | 12 / 12 | 4 | 8 / 9 | 2.32° |
| Flexible with reset | 24 | 20 / 4 / 0 | 11 / 13 | 4 | 11 / 12 | 2.57° |
| Flexible with fixed response | 26 | 20 / 5 / 1 | 11 / 15 | 6 | 9 / 10 | 2.39° |

The flexible player gained a second hit on 165203 and 165231 over the rate carrier. Relative to historical carry, it also picked up 165230 and lost 165219. Reset traded the successful opening on 165221 for an extra pair on 165223. Fixed also turned 165219 into a triple. [CL1670](../cl1670_recourse_factor/README.md) isolates the role of response learning. All medians stayed one, with 22 activations per player, no activation on held balls, no powered fourth hit and no device changes. Measured rapid turns use the prior three-read convention. The shared window is the intersection of the six players' activity. Travel follows the existing 133 ms post-stop measure.

Independent Python reconstruction plus command reissue covered 2,100 readings per new player. The verifier regenerates the player and physical response from stored delivered detections and gate evidence. It does not rerender those pixels. Cost was 42.06 CPU seconds for practice, 4.15 for film transfer and 902.95 for active generation and verification, excluding reused generation.

To reproduce from the root in a copy retaining the two protocols, use the following modules. Prior committed inputs including the CL1658 carrier must be present.

```sh
python -m scripts.continual.motor_recourse
python -m scripts.continual.motor_recourse_screen
for g in 0 1 2 3; do
  for mode in flex early reset fixed; do
    python -m scripts.continual.motor_recourse_play "$g" "$mode"
  done
  python -m scripts.continual.motor_recourse_score "$g"
done
python -m scripts.continual.motor_recourse_score
```
