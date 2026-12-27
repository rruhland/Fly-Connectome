# CL1721 · Earlier movement bought more steering than a late cue

**Of 19 potentially recoverable pairs, joint changes after the second mark recovered only two while preserving the first powered lift closely.** Allowing a lower but still qualifying lift raised that to eight. Starting at activation raised it to 17. These are best choices in hindsight for each case, including different answers for different actuator responses to the same launch.

[Protocol](PROTOCOL.md) · [Implementation](../../scripts/continual/steering_room.py) · [Tests](../../tests/test_steering_room.py) · [Scores and motion](results.json.gz)

[CL1714](../cl1714_repeat_cause/README.md) canceled outgoing speed in one direction after physical contact two. Here 312 bounded drive changes per start point compete with the unchanged motion. Each branch recomputes feedback and the ordinary arm dynamics. No change to gravity, momentum at contact, spin or paddle. Each changed movement starts from the same original memory. Its later readout still uses the prior film. The actuator evolves with the new commands. An edited opening can make later observations inconsistent.

## On the 48 lively reissues

Twelve distinct camera histories, four changes of actuator order each. The prior reached one / two / three powered lifts on 44 / 22 / 1. Count consecutive contacts from the second physical touch before expiry, over 50 mm/s upward and at least 45 mm rise. All nominal maxima here also hold at 50 mm. The baseline tallies change with timing.

| Earliest change | Reach 1 / 2 / 3 | Rescued of 19 | Rescued across timings | Rescued at matched lift | Matched and quiet | Median correction at matched lift, mm/s |
|---|---:|---:|---:|---:|---:|---:|
| Activation | 48 / 41 / 10 | 17 | 15 | 7 | 4 | 77.9 |
| First positive vertical speed | 48 / 32 / 11 | 10 | 9 | 2 | 2 | 52.1 |
| Following distinct stamp | 48 / 30 / 9 | 8 | 8 | 2 | 2 | 28.5 |

Matched means the first powered rise loses at most 3 mm and speed loses at most 10 mm/s relative to the prior at nominal timing, allowing improvements. Quiet adds no rapid measured or commanded pitch turns on the active interval and at most .2° extra measured travel during the available tail up to 16 reads. The last column maximizes the signed change opposing the outgoing velocity on each of the 19. This may overcorrect. Timing checks use one movement for nominal and ±10 ms. Each column and each threshold uses its own best branch. The first power on the 19 original cases rose **88–146 mm**, leaving room above the gate.

Keeping the quiet test while relaxing the matched-lift condition gives 34 / 30 / 28 pairs respectively, falling to 31 / 29 / 26 across timings. The best single activation change on this same panel gains 20 powers and loses ten, taking 67 to 77, with rapid turns rising from 43 to 78 measured and 44 to 118 issued. It drives all three requested rates harder before braking. The best shared changes starting at either later cue reach only 71 powers.

## Weak rebounds

On the other 48 reissues the original earned 34 powers overall. Starting changes at activation, first rise or second mark allowed at most 7 / 13 / 14 pairs respectively at 45 mm. Requiring a quiet movement at 50 mm and two powers at 45 mm across timings left 2 / 1 / 0. No weak triples or lively fours. These are finite searches, with no proof of impossibility.

Keep the reference player. Test learning from earlier releases, allowing the learner to trade surplus height for a closer landing while protecting weak lifts. Check any resulting motor changes with new images.

### Reproduction

Run from the repository root in the [CL1710 environment](../cl1710_delay_readout/README.md) with this study's output absent.

```sh
.venv/bin/python -m scripts.continual.steering_room
.venv/bin/python -m pytest -q tests/test_steering_room.py
```

35.75 CPU seconds including compilation and source validation.
