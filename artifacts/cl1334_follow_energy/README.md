# CL1334 · Learning when to save travel for the next contact

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/follow_energy.py) · [Weights](fit.json) · [Screen](../../scripts/continual/follow_energy_score.py) · [Results](results.json) · [Tests](../../tests/test_follow_energy.py)

**Delayed credit produced five pairs on the stronger starts where training for one hit got none.** Training for just one hit gave three more successes on each of the two weaker surfaces. This suggests a role for rapid estimates of how far the current rebound can go.

The same 44 coefficients output a direct joint increment for shoulder, elbow and wrist. The function sees each joint's learned early response, prepared position, relative travel, mean travel, last increment, arrival speed, rebound estimate and radial basis features of time relative to the forecast second collision. At the first visible rebound it can revise the time and ratio. Commands remain within the same bounds. A training teacher measures rise, speed, radius and changes in commanded velocity. Delayed credit also includes impact three and consecutive wins. The training examples include unsuccessful lifts. Sample populations of feedback weights with no gradients, with matched exposures for both objectives. Use CL1328 original and CL1323 under changing .525–.75 rebounds and noisy simulated timing and revisions. The selected two-hit fit scored 192 powered seconds and 68 pairs over 256 practice cases. The one-hit fit scored 203 and zero.

The screen reuses previously recorded starts, side motion, opening estimates, first revision and expiry. No revision is taken until the corresponding observation arrives in the source trace. Subsequent measurements do not change under edited pitch. Two missed activations, one per source panel, remain failures. Denominators below include them. Each cell counts **powered second contacts / consecutive pairs**.

| Rebound, 16 offers each | Archived | One | Pair | Pair without revision | Pair with shoulder and elbow association swapped | Pair with .55 opening estimate |
|---|---:|---:|---:|---:|---:|---:|
| CL1296 .555 | 8 / 0 | 13 / 0 | 10 / 0 | 10 / 0 | 6 / 0 | 11 / 0 |
| CL1296 .715 | 13 / 3 | 13 / 0 | 13 / 5 | 13 / 2 | 13 / 5 | 13 / 5 |
| CL1330 .54 | 3 / 0 | 4 / 0 | 1 / 0 | 1 / 0 | 0 / 0 | 1 / 0 |
| CL1330 .61 | 14 / 0 | 14 / 0 | 13 / 0 | 13 / 0 | 9 / 0 | 13 / 0 |

On .61, delayed credit raised average third rise from 9.7 mm to 19.6 mm across activated starts with missing thirds scored zero. No pair. On .715 only six reached the third impact for the delayed readout. A fixed opening estimate was competitive, while this flight's revision mattered. See [CL1335](../cl1335_lift_choice/README.md) for feedback.

Run `python -m scripts.continual.follow_energy` and `python -m scripts.continual.follow_energy_score`. CPU 86.41 and 1.35 s.
