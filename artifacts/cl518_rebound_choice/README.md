# CL518 · Selected-action learning after full-information practice

[Plan](PROTOCOL.md) · [Memory and evaluation](../../scripts/continual/rebound_choice.py) · [Evidence](results.json) · [Tests](../../tests/test_rebound_authority.py)

For each of 19 actions, use online recursive ridge regression of the legal return indicator centered at one half. Features are the initial public arrival estimate and the observed change at the rebound trigger. Start with all alternatives' outcomes on the first 12 [CL515](../cl515_rebound_authority/README.md) development launches. At each subsequent decision take the largest predicted value. Update only the selected action on its measured reward. Frozen stops learning after practice. Reset restores that practice at every launch. Cold starts empty. Global uses an intercept alone and cue omits the new optical difference. Teacher continues receiving outcomes on all branches. Index 15 was chosen after inspecting all cases.

| On 37 subsequent opportunities | Legal | Stable | Saved | Lost |
|---|---:|---:|---:|---:|
| Original | 25 | 23 | 0 | 0 |
| Online | 23 | 21 | 1 | 3 |
| Frozen | 22 | 20 | 1 | 4 |
| Cold | 25 | 23 | 0 | 0 |
| Reset | 22 | 20 | 1 | 4 |
| Cue | 25 | 23 | 1 | 1 |
| Global | 25 | 24 | 2 | 2 |
| Teacher | 22 | 19 | 1 | 4 |
| Retrospective index 15 | 27 | 24 | 4 | 2 |

The online readout changed 29 decisions. Its one-return lead over frozen and reset disappears after removing one launch. Even full outcomes at test did not recover the original total. The selected-action learner paid three displaced wins for one save. **Stop the readout.** The fixed fourth principal direction deserves an independent full-game test against the unmodified rolling player. Selection on the full development panel biases its apparent advantage. This replay always returns to the recorded trajectory for the next decision, even after a changed outcome.

Run `python -m scripts.continual.rebound_choice` under CL510 settings after CL515. Primary, 2.08 CPU seconds.
