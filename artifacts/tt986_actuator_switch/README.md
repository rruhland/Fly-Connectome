# Transfer across new command gains with one earlier movement

[Registration](protocol.json) · [Scores](summary.json) · [Controller](../../scripts/experimental/tt986_actuator_switch.py) · [Independent replay](../tt987_switch_replay/README.md) · [Public wrapper](../tt989_calibrated_player/README.md)

Each pair of starts has a newly drawn five-dimensional gain vector. Keep the same three-return diagnostic cap as [TT984](../tt984_actuator_play/README.md). Use eighteen other historical TT905 assignments in order starting from their original first memory. Each role keeps its own timing and movement estimates throughout. Each serve starts with a calibration movement of 18 control periods. Include replacement serves on assignments 38 and 45.

The single example control remembers how far each encoder moved under the same command on the original arm, then estimates the new scales from the ratios of the observed displacements. It needs just five saved numbers. All three roles issue the same probe. No gain or applied command is available to any player.

| Learning history | Earned, maximum 54 | Immediate failures | Mean absolute scale error | Total per two starts |
|---|---:|---:|---:|---|
| No prior calibration | 43 | 2 | 0.0939 | 6 3 6 3 5 6 2 6 6 |
| 11 calibration movements | 52 | 0 | 0.0186 | 6 6 6 6 6 6 4 6 6 |
| One calibration movement | 52 | 0 | 0.0177 | 6 6 6 6 6 6 4 6 6 |

Both transfer policies improved four settings, fewer than the requested five. The baseline hit the cap on the remaining five so this part of the planned test could not pass. Both improved nine returns with fewer zeros, without changing any other start's score. Prefer one stored movement under the efficiency criterion. Evidence is restricted to multiplicative command scales and the same initial posture, with a short movement available before play. There was no sensor noise or structural change to the arm. These are historical capped diagnostics.

Run `python -m scripts.experimental.tt986_actuator_switch run 0` in slots 0 through 2, then `report`. The three roles used 211 CPU seconds.
