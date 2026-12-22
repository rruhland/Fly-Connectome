# Body 12 · Recheck the late pre-contact forecast

In the Body 11 data, reducing the maximum forecast lead from 75 to 46 ms
lowered average absolute error to 18.32 mm with 266 matches. Frozen
19.25, ball 20.99, feedback 19.46 and wrong-time commands 19.46 mm.
This is exploratory timing selection on the previous test data.

Freeze the 12–46 ms timing rule, the original inputs, four development
releases and ridge fit. Evaluate new nominal 16201–16206, load
16301–16306, mixed 16401–16406 and lag 16501–16506 with the Control 01
lag parameters. Reuse the described Body 11 setup, both sequences of
controllers and the same held-out evaluator. Report earlier forecasts
from the same releases separately. Include per-environment comparisons,
sampling coverage, after-contact exclusions and timing. First attempt
pairs start identically. These are correlated tests.

Advance to action-effect testing only if the late full online model
beats frozen, delayed action and feedback alone overall and after
removing the best whole-drop difference, covers at least half of
qualified rises and has positive median lead. Record any per-panel
regressions. Passing this criterion cannot establish causality or justify
a change to hardware output by itself.
