# CL574 · Can vision distinguish the arrivals that broke robust returns?

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/shifted_vision.py) · [Verifier](../../scripts/continual/shifted_vision_score.py) · [Evidence](results.json) · [Tests](../../tests/test_passive_loss.py)

Select the five CL566 cases that passed nominal and ±1 mm but failed at an intermediate ±.5 mm. Replay to the original exposure and check joint readings and cue. Restore the public tracker, perturb the ball after exposure, render the changed scene, and use the same selected teacher commands across heights. All 25 native legal outcomes matched. Isolated crossing labels, including the CL514 consistency check, were evaluation only.

Using the timing idea from arrival_observability, wait one tick after the public reversal trigger. Refresh two ticks later when the forecast leaves at least eight ticks. All 25 had an estimate and contact, with at least 11 ticks between estimate and contact. The median absolute errors on the 20 shifts were 17.78 mm reusing the nominal estimate, 11.41 mm at the first read and 8.25 mm after conditional refresh. All 15 changes of at least 10 mm had the right sign relative to the nominal prediction. A nominal counterfactual is unavailable during play.

Only 14/20 predictions were within 10 mm, below the required 16. Four of six misses came from case 7223. Stop before intervening. Even .1 mm error occurred on a failed fixed movement in 11479. These are selected teacher diagnostics with assisted cue times. No live motion or qualification claim. Run slot 0 first, then slots 1 through 4 together.

Use CL524 settings and run `python -m scripts.continual.native_batch shifted_vision 0`, repeat with slots 1 2 3 4, then `python -m scripts.continual.shifted_vision_score`. Recorded CPU seconds including verification were 193.61.
