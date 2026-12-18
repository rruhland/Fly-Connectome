# CL586 · Two development rosters for matched movement tests

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/paired_rosters.py) · [Verifier](../../scripts/continual/paired_rosters_score.py) · [Evidence](results.json) · [Tests](../../tests/test_return_pace.py)

Restore the original online and rolling native decisions from the two 24-start rosters. Account for three unplayable replacement feeds at zero before mapping absolute times into local movements. Check command reconstruction and complete replay counts. CL488 produced 98 legal returns from 122 attempts, CL523 produced 42 from 66. All five CL523 immediate losses persisted across every CL582 policy. Their launch IDs are 9490, 4787, 8642, 9822 and 14798.

The saved states allow changes to be measured on exactly the same arrivals. These are evaluator snapshots. The player receives the historical public cue and body inputs. A rescued shot changes the future, so sums of isolated saves cannot update streak scores.

Primary implemented and verified this study. CPU seconds reported by the study were 269.98.

Use CL524 settings. Run `python -m scripts.continual.native_batch paired_rosters 0 1 2 3`, then `python -m scripts.continual.paired_rosters_score`.
