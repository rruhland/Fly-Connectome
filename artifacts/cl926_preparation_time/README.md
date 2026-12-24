# CL926 · Travel time was valuable before the flight forecast settled

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/preparation_time.py) · [Results](results.json) · [Tests](../../tests/test_reverse_reach.py)

On the 65 [CL925](../cl925_early_reach/README.md) follow-ups, start each fit from the actual reference at the indicated event. Add the observed lead to the time left at the cue and supply the later cue forecast in hindsight. Keep the wider time range, speed limits, exit target and clearance checks. Exclude one successful opening. The cue recheck reproduced every stored wide result.

| Event | Median cycles ahead | Fits | New on faults / wins | Of 28 free-pose gains |
|---|---:|---:|---:|---:|
| Ordinary cue | 0 | 13 | 0 / 0 | 0 |
| CL922 intermediate | 4 | 19 | 3 / 3 | 3 |
| First inward | 12 | 29 | 12 / 6 | 10 |
| Previous legal return | 39 | 36 | 16 / 7 | 14 |

New counts compare each event with the cue. Some fits also disappear as the local search changes. Starting at the first inward reading cleared the six-case threshold to test early prediction. The previous legal return occurs before the next opponent shot is known. These hindsight fits give no evidence of actual legal returns. [CL927](../cl927_early_motion/README.md) removes access to the later flight estimate during prediction.

Run `python -m scripts.continual.preparation_time`. Recorded CPU 18.45 s.
