# More contact alone did not yield legal returns

[Plan](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt916_contact_objective.py)

In TT38's training loss, a glancing contact producing poor departure can be more expensive than missing the ball. Put any separated contact ahead of a miss and direct failed departures toward the velocity needed for a 0.6 s ballistic return to mid-table. Both conditions use the same pseudorandom draws, initial movements, legal score and trial counts. Reproduce all TT915 controls before interpreting the modification.

| Nominal objective | Round 1 contacts | Round 2 | Round 3 | Robust repairs |
|---|---:|---:|---:|---:|
| Original | 92 | 93 | 67 | 0 |
| Contact first | 92 | 123 | 127 | 0 |

Each round contained 224 candidates. Both conditions gave zero legal returns at the nominal observation throughout the search. The negative observation offset alone produced 21 legal finalist assessments across the seven arrivals with the alternate objective, versus one with the original. Stop local search. Do not count offset results as native plays.

Run `python -m scripts.experimental.tt916_contact_objective run`. 10.9 CPU seconds excluding setup.
