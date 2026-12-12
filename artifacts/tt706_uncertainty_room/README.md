# Can we grade a stroke with only ten prior samples?

**Stop the shortcut.** On 148 TT643 practice histories, starting the nominal body with ten earlier samples reproduced 138 earlier binary labels (93.2%). The minimum was 95%. This compares two estimates on identical commands. Neither serves as the physical reward. The runner raises an assertion at the comparison and never reaches TT573. [TT707](../tt707_full_window/README.md) restores the omitted history.

The underlying question came from an independent Sol review of TT476. The planning teacher checks a movement with two additional estimates of ball motion and spin. Before fitting a policy to these extra tests, bound how much the tests could improve the ordering of actual successes and failures. Use 13 previously issued interventions per incoming ball. Compare each genuinely paid movement to every failed one from the same starting point, once across all pairs and once holding nominal legality and approximate nominal cost fixed.

[Protocol](protocol.json) · [Runner and comparison functions](../../scripts/experimental/tt706_uncertainty_room.py)

```bash
python -m scripts.experimental.tt706_uncertainty_room design
# Expected stopping assertion reports 138 matching labels.
python -m scripts.experimental.tt706_uncertainty_room run
```
