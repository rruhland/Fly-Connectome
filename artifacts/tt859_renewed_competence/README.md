# Relearn when to use the left movement after the base motor changes

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt859_renewed_competence.py)

The learner gets the same nine TT820 demonstrations for all comparisons. TT848, TT850 and TT856 contributed 30, 27 and 11 earlier outcomes for the current base movement. The learner estimates the local rate of legal returns for the two movements from the first public camera cue using TT823. Update the chosen movement after an actual award. All arms continue timing from TT856. One point per historical TT821 launch. These are broader practice points with left requests on earned replies. No fresh streak credit.

| 18 points | Total | First 9 | Median | Paid on left cues | Wing uses | Answers | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base only | 81 | 28 | 3.5 | 36/49 | 0 | 80 | 151 |
| Carry | 110 | 54 | 4 | 56/68 | 22 | 110 | 206 |
| Freeze selector | 102 | 45 | 4 | 50/63 | 15 | 102 | 170 |
| Learn selector from empty | 68 | 34 | 4 | 32/44 | 31 | 68 | 132 |

Carry passed the practice gate. Three first changed strokes saved and two spoiled compared with base. The fourth point accounted for 20 of 29 additional returns against base and six of eight against frozen. The same point accounts for 19 of the 20 extra returns in the first half against cold. This calls for replication. Final competence data have 136 entries, and timing has 124 faults and 3,248 wins. Continue this branch from carry-17.

Run `python -m scripts.experimental.tt859_renewed_competence 0` through worker 3, then `report`.
