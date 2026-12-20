# CL645 · Correction learned during movement saved two returns

[Protocol and source](PROTOCOL.md) · [Rule](../../scripts/continual/achieved_error.py) · [Verifier](../../scripts/continual/achieved_error_score.py) · [Tests](../../tests/test_shared_moments.py) · [Results](results.json)

Keep CL640 direct feedback fixed. At every short goal boundary compare the intended encoder angles with the observed ones. Add the error to the correction that was just used. Fit a shared per-axis regression from six local features to the corrected reference displacement. Use the result immediately, including after mistakes. This is inspired by iterative learning control. The memory generalizes across distinct movements through local features. Four independent streams each carry memory across six CL510 starts. Perturbation replays fork from the same earlier state and cannot alter later experience.

| Memory | Legal of 93 | Stable | Saved | Lost | Mean joint error in command units |
|---|---:|---:|---:|---:|---:|
| Frozen | 60 | 52 | 0 | 0 | .1560 |
| Carry | 62 | 53 | 2 | 0 | .1500 |
| Clear per game | 60 | 52 | 2 | 2 | .1507 |
| Rotate joint labels | 59 | 52 | 1 | 2 | .1600 |
| Last error | 58 | 47 | 2 | 4 | .1548 |

The error is measured on each controller's own completed intervals. Those sets differ slightly. Carry is promising but missed the required three net gains. Close this rule without changing thresholds. No live improvement claim. The earlier rolling player with its extra optical revision still has 69 legal and 64 stable.

The evaluator verified every history and update, independently replayed native outcomes and reconstructed 24,740 nominal controls. Run `python -m scripts.continual.native_batch achieved_error 0 1 2 3` then `python -m scripts.continual.achieved_error_score`. Primary implementation and verification. CPU 80.78 s.
