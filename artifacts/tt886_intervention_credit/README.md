# Train a corrective action from four matched native awards

[Design](protocol.json) · [Outcomes](summary.json) · [Implementation](../../scripts/experimental/tt886_intervention_credit.py)

TT885 found little transfer by similarity of incoming flight alone. Instead group movements by the largest predicted error after the arm has already begun its swing. Use three estimates at cue +10, from public ball observations and the expected paddle motion under the current controller. These measure proximity to the rim, insufficient clearance or length, and excess length. Use TT879 units and include approaches within one unit of any boundary or beyond. This selected 50 of 477 ordinary approaches in the first 30 attempts on TT872. Counts and nine failures were known before practice.

For each selection, run the unmodified stroke and three alternatives, all from the same recorded native prefix. Request 35 mm of centering, 12 cm additional net height, or 0.25 m/s less normal speed. Joint limits and bounded inverses can limit the change. Reissue all 200 tapes through the award. Learn each action's score within the group by adding one for a rescue, subtracting one for losing a win and ignoring ties. On equal positive scores prefer the action associated with the predicted error.

| Choice | Saves | Lost wins | Legal of 50 |
|---|---:|---:|---:|
| Original | 0 | 0 | 41 |
| Center | 6 | 4 | 43 |
| Lift | 3 | 2 | 42 |
| Brake | 2 | 1 | 42 |
| Learn from zero, score before each update | 2 | 1 | 42 |
| Fitted after these same trials | 5 | 0 | 46 |
| Perfect hindsight | 7 | 0 | 48 |

The final fit agreed exactly with choosing the action associated with the predicted error. Both immediate misses were repaired in this fit. The short group had a tie between center and lift. These matched rescues change future deliveries, so they provide no streak credit. [TT887](../tt887_credit_transfer/protocol.json) tests transfer.

Run `python -m scripts.experimental.tt886_intervention_credit 0` through worker 3 then `report`. 427 worker CPU seconds. The initial design call lacked a reference to the public blade model and was corrected before any scoring.
