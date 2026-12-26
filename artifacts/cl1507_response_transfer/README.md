# CL1507 · Can two practiced strokes cover a third racket?

[Protocol](PROTOCOL.md) · [Development starts](deck.json) · [Player and games](../../scripts/continual/reciprocal_transfer.py) · [Scoring](../../scripts/continual/reciprocal_transfer_score.py) · [Results](results.json) · [Tests](../../tests/test_reciprocal_transfer.py) · [Direct interventions](../cl1509_fault_reissue/README.md)

**Keep the released player unchanged.** The continuous blend saved two openings on the intermediate racket relative to ordinary practice. It also lost 20 returns across the first three games, before the material changed. The hard switch scored best overall, with a fragile advantage over the ordinary player. Neither comparison supports promotion.

## What was learned

Use the last twelve familiar [CL909](../cl909_intercept_games/README.md) launches. The evaluator changes the damping of the learner's racket from 25 to 80 and back without notice. The direct practice banks come from CL908 and [CL1493](../cl1493_interactive_credit/README.md), designed around response ratios 1.89 and 1.527. There is no bank trained for damping 80. The [CL1505](../cl1505_measured_practice/README.md) motor failed its prior screen and remains separate.

All players update their optical gain. Each has its own history, retained between starts. At the next stroke, use up to 60 public camera and encoder readings from the preceding stroke to estimate the jump in ball velocity along the racket normal divided by the closing speed. The continuous player converts this ratio to a fraction between the two practiced **reciprocal** responses. This assumes the needed closing speed at a fixed desired impulse scales with inverse response. Update the fraction by two thirds of the observed difference. Hold if unreadable. Blend joint displacement, terminal rate and timing for the current cue and decode one smooth movement. Retain early optical revision. [CL1497](../cl1497_optical_action/README.md)'s hard player instead selects a whole bank using a two-state probability. Two fixed players isolate the value of the motor banks. The optical cameras, forecast and recovery remain assisted as in CL909.

## Native games

| Controller | Ordinary, 3 | Intermediate, 6 | Restored, 3 | Total | Median | Immediate losses | Best |
|---|---:|---:|---:|---:|---:|---:|---:|
| Continuous | 7 | 4 | 12 | 23 | 1 | 3 | 6 |
| Hard switch | 27 | 7 | 13 | 47 | 3.5 | 3 | 15 |
| Always original | 27 | 2 | 16 | 45 | 2.5 | 5 | 15 |
| Always alternative | 9 | 11 | 12 | 32 | 2 | 2 | 7 |

The live player and an independent native replay agreed across 48 completed games, 147 legal returns and no opponent misses. Public reconstruction verified all 195 decisions, including 173 readable updates. For continuous, 23 readings followed a win, six followed a fault, five earlier strokes lacked a reading, and the final fault had no later decision. Mean blend fraction was .177, .391 and .103 across the three phases. In the results, the inherited medium label denotes the intermediate condition here. The choices field sums blend weights for continuous. All decisions are listed individually.

The hard switch started the first changed game using the alternative and scored four. The alternative had been selected after a **stock** fault with measured ratio 1.573 on game three. This lucky choice alone accounts for more than the two-return margin over always original. Removing the fourth game reverses the margin. Conversely the continuous player went to .670 on the second opening after a 1.123 reading on the first ordinary game. The continuous motor can move substantially on one unusual observation.

At the first command difference on matching public histories, continuous won two shots original lost and displaced none, won two hard lost and displaced two, won one alternative lost and displaced two. These contrasts do not isolate the very last reading. [CL1509](../cl1509_fault_reissue/README.md) does. Later shots depend on the reactive opponent's reply and recovery.

| Controller | Measured turns per approach | Per recovery | RMS speed in rad/s | Jerk per speed in 1/s² |
|---|---:|---:|---:|---:|
| Continuous | 3.29 | 9.97 | 2.13 | 1,110 |
| Hard switch | 2.64 | 8.91 | 2.20 | 1,138 |
| Always original | 2.93 | 8.13 | 2.07 | 1,222 |
| Always alternative | 3.77 | 11.05 | 2.22 | 1,119 |

Continuous failed the movement, median, transfer and trimmed total checks. Exposure differs across games. No dedicated training on the intermediate response, new qualification, real-arm result or general retention claim. CPU recorded for successful play, verification and scoring was 839.98 seconds, excluding setup and interrupted starts before play. After correcting a filename collision, the old CL1053 scripts match their original hashes. Reproduce in a disposable native checkout without this study's generated data.

```sh
python -m scripts.continual.reciprocal_transfer allocate
python -m scripts.continual.native_batch reciprocal_transfer 0 1 2 3
python -m scripts.continual.native_batch reciprocal_transfer 4 5 6 7
python -m scripts.continual.reciprocal_transfer_score
python -m pytest -q tests/test_reciprocal_transfer.py
```
