# CL1765 · Should a fast arm use a stronger lift?

**One more arm reached a first powered lift. Two lost a repeat.** On 24 new arms, the stronger motor on selected arms earned 32 powers against 33 for the reference. With the same selection, updating arm response during each attempt earned two extra powers over freezing the estimate. Keep the reference. No real hardware involved.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/drive_choice.py) · [Online motor](../../scripts/continual/drive_choice.cjs) · [Verification](../../scripts/continual/drive_choice_score.py) · [Summary](../../scripts/continual/drive_choice_summary.py) · [Results](results.json) · [Tests](../../tests/test_drive_choice.py) · [Hashes](files.sha256)

## Separate three sources of skill

1. Previous practice supplied both the normal motor and [CL1759](../cl1759_lift_archive/README.md)'s archived cell 15. That study proposed a rule after seeing its results. Here the rule was fixed before new simulations.
2. [CL1750](../cl1750_table_observer/README.md)'s table estimate uses the current preparation to predict the three-read response to a step. Use the stronger law for this attempt if the mean over shoulder, elbow and wrist flexion exceeds .45. No access to true actuator response. The motor remains feedback driven.
3. During movement the estimate can update on each observed joint increment. Frozen keeps the post-preparation estimate with the same selection. Each comparison still receives its own camera images and encoders.

Each first attempt changes setup. Vary frame delivery, release and spin, rebound, mounting and arm dynamics, including secondary oscillations and mixed-speed joints. Each launch generated three streams, the reference, the stronger cell and the selected motor frozen. The selected and inverted active actors each use one entire stream determined before play. They never splice observations or read outcomes to choose a stream. The verifier reproduced rate decisions, issued commands, measured pitch and simulated contacts. Four additional unlaunched holds had zero active decisions.

| Motor | Lifts 45 / 50 mm | Reached 1 / 2 / 3 | Minima | Rapid turns issued / measured | Peak travel after expiry |
|---|---:|---:|---:|---:|---:|
| Reference | 33 / 32 | 21 / 10 / 2 | 32 / 31 | 30 / 19 | 1.74° |
| Always stronger | 31 / 30 | 22 / 8 / 1 | 31 / 30 | 30 / 16 | 3.01° |
| Selected | 32 / 31 | 22 / 9 / 1 | 31 / 30 | 30 / 14 | 3.01° |
| Inverted | 32 / 31 | 21 / 9 / 2 | 32 / 31 | 30 / 21 | 1.93° |
| Selected frozen | 30 / 29 | 22 / 8 / 0 | 30 / 29 | 29 / 12 | 3.01° |

Median one, no fourth or eighth lift. Count consecutive rises of at least 45 or 50 mm starting at physical contact two, before expiry and above 50 mm/s upward paddle speed. Minima sum the worst grade on each launch over 13 offsets within ±10 ms with commands fixed. Nominal tests used actual camera feedback. Full five-axis turns above use each actor's own movement duration. Matched windows exclude 176517. Measured jerk per speed fell 485 → 439 s⁻² but speed rose 19.54 → 20.78°/s. Travel after expiry measures continuing motion under a held reference in simulation. It cannot establish physical stopping distance.

## Which changes mattered?

The stronger law was selected on 16 arms. On those arms it earned 23 against 24. Three attempts account for the difference.

- **176511** gained one opening, including at all tested shifts. Paddle speed at physical contact two went from .017 to .131 m/s.
- **176515** lost the second lift. The first rise went from .104 to .142 m and there was no third contact.
- **176522** lost the third lift. First rise increased from .108 to .154 m. The following contact moved from .825 to .883 s. Speed at the next contact went from .099 to .027 m/s.

Comparing selected with frozen, active updates gained the second lift on 176513 with the reference law and the third on 176524 with the stronger law. There were no displaced powers on these starts. Only one extra power survived the per-attempt minimum comparison at either height. This is evidence for online arm estimation in this small sample. It supplies no evidence of learning the selection rule during the attempt, of retention across attempts or of table-only transfer to a new skill. Independent first attempts, familiar simulator family. 478.49 CPU seconds.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
for i in 0 4 8 12 16 20 24; do
    .venv/bin/python -m scripts.continual.drive_choice "$i" "$((i+4))"
    .venv/bin/python -m scripts.continual.drive_choice_score "$i" "$((i+4))"
done
.venv/bin/python -m scripts.continual.drive_choice_summary
.venv/bin/python -m pytest -q tests/test_drive_choice.py
```
