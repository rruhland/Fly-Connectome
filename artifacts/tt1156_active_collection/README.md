# Which 24 demonstrations should the learner keep?

All five rules saw the same [earlier practice archive](../tt1155_practice_archive/README.md). Each retained one successful demonstration per selected launch. Uniform sampling retained 7.32 unusual responses on average. The other rules each retained 24. The 48-example sensitivity comparison uses the same selection order. The retained indices were frozen before [TT1157](../tt1157_collection_transfer/README.md) scored either held course.

| Selection rule | How the observer chooses earlier wins |
|---|---|
| Uniform | Shuffle all successful approaches and skip launches already represented. |
| Unusual | Shuffle only wins outside TT988 standard support. |
| Extreme | Prefer the largest distance to the fifth nearest standard cue. |
| Coverage | Each unusual practice approach receives credit for its nearest retained cue. Greedily choose the winner adding most credit. |
| Balanced coverage | Same selection, with equal total weight on observed wins and faults. Primary comparison. |

For coverage, use the six-dimensional optical projection six controls after onset. An earlier unusual approach receives credit equal to one minus the squared distance divided by the squared TT988 radius, clipped below at zero. Unrepresented approaches begin at zero. Every distinct launch has equal weight, split among its unusual approaches. The balanced rule makes that assignment separately within successes and failures. Neither rule requires trajectory simulation, a sector label or a future test cue. The observer selects examples after practice outcomes are available.

The budget counts retained demonstrations. Every rule still required the complete practice stream. This experiment measures active collection from an existing archive. It does not establish that the learner can elicit the same flights in fewer physical games or adapt online on a fresh course.

[Protocol](protocol.json) · [Chosen examples](indices.npz) · [Results](summary.json) · [Source](../../scripts/experimental/tt1156_active_collection.py)

Run `.venv/bin/python -m scripts.experimental.tt1156_active_collection`.
