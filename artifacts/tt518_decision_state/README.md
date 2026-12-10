# Which body state does the direct pupil need?

At each of its five-clock decisions the teacher chooses using the body state it has already seen. In subsequent clocks the teacher's recent outputs have changed the body, so some information available on the demonstration tape tells a pupil what the teacher already did. When the pupil issues its own slightly different commands, those later encoders and actuator references can have a different meaning.

TT518 tests this causal interpretation. For the learned correction on clocks two through five, it uses the latest public flight and the body and actuator context from the beginning of this decision. It still computes its ordinary body feedback and the currently feasible signed motor command from the **actual present** joints and reference. It retrieves and regresses one action per tick. Its inputs contain no future trajectory, teacher choice, joint sequence, or near-side search. TT506 previously added onset features to the current state. TT518 replaces the post-decision body features used by the correction with the onset values. No additional coaching or score-based fit occurs in this comparison.

| Complete development streaks | Original TT503 | Earlier onset + current TT506 | TT518 |
|---|---:|---:|---:|
| 12 previously assigned starts, median / zeros / total | 1.5 / 6 / 38 | 2 / 4 / 37 | 4 / 5 / 50 |
| Six previously paid starts, median / zeros / total | 4.5 / 0 / 46 | 4.5 / 0 / 36 | 3 / 0 / 23 |

The correction kept the old six paid openings, but shortened a 23-return streak to three. It repaired three of six TT503 opening faults in the 12-start panel and introduced two opening faults on previously paid games. This is evidence of a changed direct motion, with real interference on earlier skills. TT519 is a distinct, prospectively assigned 24-streak assessment against unchanged TT503. [Scores and paths](results.json) · [Correction rule](../../scripts/experimental/tt518_decision_state.py)
