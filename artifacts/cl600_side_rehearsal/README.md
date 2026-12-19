# CL600 · Replay stronger steering against write deadlines

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/side_rehearsal.py) · [Verifier](../../scripts/continual/side_rehearsal_score.py) · [Evidence](results.json) · [Tests](../../tests/test_drift_echo.py)

Use the [private file workflow](../so101_first_drop/REAL_TRIAL.md). This entry point keeps the CL581 duplicate-image check and adds CL598 feedback to the compact timestamped controller. It has no hardware connection.

All eight recordings completed with exact proposal equality after initial alignment and 1.67 ms minimum modeled slack. All 32 motor and bus stalls were caught on the affected step and all eight late encoder starts stopped before a motion proposal. Under measured compute and a modeled 2 ms bus allowance the updating motor completed 18 of 20 with a 6.94 ms peak. Frozen completed 16 of 20 with a 6.93 ms peak. Minimum slack on successful replays reached .31 and .05 ms respectively. All six incomplete trials missed deadlines.

One offline process was pinned to a single CPU while simulation work ran on the same host. These timings vary with load and exclude RGB processing, capture, hardware scheduling and actual transport. This result supplies no evidence for physical safety or a speed difference between controllers.

Run `python -m scripts.continual.side_rehearsal_score`. Primary implemented and verified this study. Reported CPU seconds were 5.83.
