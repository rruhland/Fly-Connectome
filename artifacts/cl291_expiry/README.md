# CL291 · Expiring the low stance helps but misses a late low opportunity

[Protocol](PROTOCOL.md) · [Program](../../scripts/continual/expiry.py) · [Native test](../../scripts/continual/expiry_trials.py) · [Results](results.json)

The last successful low rescue in practice A received an inbound estimate 38 controls after outgoing packet five. Use that deadline. If still waiting, move to the median of A's 40 winning ordinary joint references. Hold it until CL242 responds at the ordinary cue. For earlier incoming estimates use the same CL290 response from A. Two controls isolate the stance and the timing. The timed resume variant switches back to the retrieved ordinary reference upon seeing a late incoming estimate. The median variant keeps waiting for the incoming ball and uses the median for ordinary strokes only.

| Recovery | B / 30 | C / 29 | Stable / 59 | Legal after deadline / 52 | Saved | Lost | Low rescues |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL290 always prepare | 15 | 14 | 23 | 25 | 3 | 8 | 3 |
| Timed median | 20 | 15 | 27 | 31 | 6 | 5 | 2 |
| Median without timer | 18 | 16 | 27 | 30 | 8 | 8 | 3 |
| Timed resume | 15 | 14 | 23 | 25 | 3 | 8 | 2 |

No setup was invalid. All 59 CL290 controls reproduced across nominal and perturbed awards. The improvement 29 → 35 still left C below the original 17 and lost one low rescue. The ordinary reference matters independently of the deadline. Do not retune it. The original player without any preparation scored 17 in each group. These development comparisons reused the original camera streams as in CL290.

Run expiry_trials separately with 1 and 2, then expiry_score under scripts.continual using CL161 settings. The 207 distinct interventions used 70.10 CPU seconds.
