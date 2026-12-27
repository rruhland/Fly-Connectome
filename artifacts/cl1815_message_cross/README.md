# CL1815 · The stored experience predicts errors better than it changes behavior

Using the latest earlier error from a matching setup predicts all four message components better than a fixed practice average on repeats. It also beats using the most recent experience when restoring equipment. But even giving the learner the error of the *current completed attempt* lost two powers. **Change what the motor is trained to do with an experience.** [CL1816](../cl1816_next_advantage/README.md) tests the value of changing the next movement directly.

## What repeats

| Group | Predictor | Mean absolute errors for rebound, rise 1, rise 2, tracking |
|---|---|---|
| 24 repeat | Practice average | .72 / .45 / .61 / .46 |
| | Retrieved | .21 / .16 / .17 / .22 |
| 8 change | Practice average | .46 / .38 / .46 / .39 |
| | Retrieved | 1.17 / .83 / 1.20 / .49 |
| 8 restore | Practice average | .83 / .52 / .60 / .39 |
| | Most recent | 1.27 / .68 / .98 / .40 |
| | Retrieved | .10 / .07 / .22 / .26 |

These are absolute errors on the clipped, zero-imputed teaching signal. The numbers are dimensionless. Accuracy can include correctly predicting missing values. Within an installation the complete Ready prefix repeats exactly. All 24 repeated and eight restored keys correctly identify an eligible earlier experience. On a change neither source has seen that setup. Different response, attitude and paddle material change together, so disambiguating them remains open.

## What a different sample buys

Cross all 48 stored baseline messages with each of 48 complete films. Average inside targets before summing so every drop gets equal weight. Keep each original optical film, pan, roll and expiry. Recompute pitch feedback, quantized encoders, commands, physical contacts and 13 timing scores. Only three out of 2,304 pairings gained any power, all on 181307. Its near miss at 44.89 mm happened on the first drop, without any preceding experience in its history.

| Source for the change | Pairs | Powers | Floor | At 50 mm | 50 mm floor |
|---|---:|---:|---:|---:|---:|
| No change | 48 | 77 | 71 | 74 | 68 |
| Exact rehearsal | 48 | 75 | 69 | 73 | 65 |
| Same installation, other release | 112 | 75 | 69 | 73 | 65 |
| Other installation, same material | 480 | 75.17 | 68.83 | 73 | 64.67 |
| Same response range, other material | 512 | 75.75 | 68.75 | 73.06 | 63.31 |
| Opposite range | 1152 | 76.38 | 69.33 | 73.62 | 65.88 |

Source outcomes also fail to support transfer. The two failures yield no update. Other releases with a single power average 76.35 and those with multiple powers 75.27 after target balancing. These are descriptive groupings. Future and privileged comparisons cannot act in a player.

With earlier messages only, retrieval yielded 76/70 powers/floor. Repeating the most recent, using the practice mean and having perfect knowledge of the latest eligible same installation all got the same score. Halving the change tied 77 powers but lost one at worst timing. Flipping or doubling scored 75. Single-channel changes for rebound, rise one, rise two and tracking scored 76, 77, 73 and 76. Removing them one at a time gave 76, 74, 76 and 77. No single change justified a new trial.

98.60 CPU s. The reference path exactly recovered every issued tape, measured pitch trace and timing count. The earlier experiences are those of the fixed baseline. See [CL1814](../cl1814_rate_message/README.md) for actual causal order, responsive optics and each actor's own experience.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/message_cross.py) · [Tests](../../tests/test_message_cross.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.message_cross
.venv/bin/python -m pytest -q tests/test_message_cross.py
```
