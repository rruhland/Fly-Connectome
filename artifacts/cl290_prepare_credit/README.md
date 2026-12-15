# CL290 · Reading the previous shot cannot cover the cost of early preparation

[Protocol](PROTOCOL.md) · [Native trials](../../scripts/continual/prepare_trials.py) · [Memory](../../scripts/continual/prepare_credit.py) · [Score](../../scripts/continual/prepare_score.py) · [Histories](results.json)

All recovery and strike demonstrations now come from CL242 A alone. During paired practice on A, omit the queried launch's demonstrations. Early preparation there saved eight and displaced eight of 40 previous wins in 55 attempts. Freeze the movement library for CL242 B and the 29 earned shots of CL255 stock C. The online decision estimates which action will return the ball from the fifth outgoing camera packet. It receives only the award for that action on each evaluation shot, after the launch. The historical perception and opponent response stay fixed up to the usual cue.

| Preparation policy | B / 30 | C / 29 | Stable / 59 | First five per group / 10 | Used | Saved | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Online | 15 | 15 | 25 | 3 | 39 | 2 | 6 |
| Frozen or reset to practice | 16 | 15 | 25 | 3 | 36 | 2 | 5 |
| No practice of choice | 16 | 16 | 26 | 3 | 41 | 2 | 4 |
| Wins only | 15 | 15 | 25 | 3 | 40 | 2 | 6 |
| Faults only | 16 | 15 | 25 | 3 | 33 | 2 | 5 |
| Raw outgoing estimate | 18 | 16 | 26 | 3 | 40 | 3 | 3 |
| Ignore context | 15 | 15 | 24 | 3 | 29 | 1 | 5 |
| Always | 15 | 14 | 23 | 3 | 59 | 3 | 8 |
| Never | 17 | 17 | 27 | 2 | 0 | 0 | 0 |
| Hindsight | 19 | 18 | 30 | 3 | 3 | 3 | 0 |

Stop the outgoing decision. Even perfect selection could save only three. Six of the eight displacements were ordinary recovery choices. Two were low attempts. All 114 original native outcomes and 15 repeated low choices from CL289 matched, with no invalid movements. The largest prefix error was below 6.2e−13. The test groups are separate from preparation practice, although their histories have informed earlier research. No full games or qualification.

Run prepare_capture once for missing cuts, then prepare_trials with 0, 1 and 2 and prepare_score under scripts.continual using CL161 settings. Capture and trials 155.16 worker CPU seconds, scoring .08.
