# CL673 · Practice quality improved the direct controller on matched arrivals

[Protocol](PROTOCOL.md) · [Practice reader](../../scripts/continual/expanded_effects.py) · [Audit](../../scripts/continual/expanded_effects_score.py) · [Tests](../../tests/test_expanded_effects.py) · [Results](results.json) · [Active transfer](../cl674_expanded_games/README.md)

Keep the CL640 acquired inverse and its encoder feedback. Add measured joint responses from [CL659](../cl659_mode_feedback/README.md) to the original 70 CL636 query examples. The combined 80 practice launches exclude the 93 CL510 evaluation approaches by launch ID. The new measurements include both successful and failed results from 14 choices on a common prefix. Use robust labels from practice only. The learner fits desired changes of reference, tracking lag, velocity and recent command at successive times from the incoming public forecast and side. The arm chooses commands again every cycle. The matched task still supplies the initial forecast, direction and posture. Legal decisions are separate interventions, not streaks. Stability requires legality at nominal and both ±1 mm offsets.

| Readout | Keys | Legal | Stable | Saved / lost vs original | Stable openings | Stable later |
|---|---:|---:|---:|---:|---:|---:|
| Rolling reference | — | 69 | 64 | 10 / 1 | 19 | 45 |
| Original | 70 | 60 | 52 | 0 / 0 | 15 | 37 |
| Add all usable rolling | 257 | 63 | 52 | 7 / 4 | 16 | 36 |
| Add stable rolling | 195 | 67 | 55 | 7 / 0 | 15 | 40 |
| Add one stable response per cue | 210 | 66 | 56 | 7 / 1 | 16 | 40 |
| Stable responses without original | 140 | 69 | 59 | 9 / 0 | 17 | 42 |
| Original plus paired change | 70 + 188 | 65 | 54 | 5 / 0 | 15 | 39 |
| Rotate paired changes | 70 + 188 | 58 | 51 | 1 / 3 | 14 | 37 |

One rolling trace terminated before its forecast and was excluded. Only 23 paired differences were nonzero. The primary expansion improved legal counts by four then two across halves, with four more stable. Advance it unchanged to games. The paired change missed the stable threshold. The stronger 140-only comparison is exploratory. The frozen movement bank benefits from more examples of later approaches, with no evidence here for online improvement. The rolling reference still has five more stable wins than even the best direct comparison.

Historical_actions independently checked alternative sources. CL232 and CL239 contain 730 distinct successful measured paths robust to perturbation across 50 approaches, but began moving at different initial postures. Reusing relative joint offsets without accounting for starting references would change their destinations. No such trajectories or future flight observations enter this study.

Run `python -m scripts.continual.native_batch expanded_effects 0 1 2 3` then `python -m scripts.continual.expanded_effects_score`. Public commands were reissued and rolling and original evidence checked exactly. Recorded CPU 102.96 s.
