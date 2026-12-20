# CL644 · Steering replicated, early movement still depends on the first views

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/early_pair.py) · [Static check](screen.json) · [Verifier](../../scripts/continual/early_pair_score.py) · [Normal](normal/results.json) · [Missing](missing/results.json) · [Comparisons](results.json)

Use the different CL628 left optics with the same +24° simulated wrist adjustment. Both signs of roll passed blank and static checks, with all 30 paired positions seen. The four first drops cross lateral drift ±.043 m/s with roll ±1.08° at 267 mm, with new simulated dynamics. Repeat under the same conditions while removing the first external and wrist detections from the estimator. Captures still occur at 30 Hz per camera. Static survey and all later views remain available. The [CL638](../cl638_survey_steering/README.md) actors are unchanged. Frozen table knowledge, no bounce practice, no outgoing target.

| Observations | Intact scores in order | Total | Survey only | Reversed | Simple −.5 | Stationary |
|---|---|---:|---:|---:|---:|---:|
| Normal | 8, 4, 11, 7 | 30 | 17 | 12 | 30 | 10 |
| Initial pair missing | 6, 3, 13, 6 | 28 | 13 | 10 | 24 | 10 |

The signed table effect helped on every drop vs survey alone and reversed. It tied simple for normal exposures and gained four with initial detections missing. Earlier CL638 favored simple by six. The value of the exact coefficient remains unresolved. These are four releases repeated under two schedules.

All intact controllers received three paired positions before movement. Losing the first detections delayed the first write from cycle 10 to 12. Normal had detectable movement 6.25 to 39.58 ms before contact. The deletion left 8.33 ms on two and **no detectable movement before contact** on two. Later flights alone cannot prove pre-contact control. Recordings passed masked reissue, prefix, exposure timing and stationary image hash checks. The static camera check and matched later observations do not establish physical safety. See the [disconnected protocol](../so101_first_drop/REAL_TRIAL.md).

With the private simulation profile run `python -m scripts.continual.early_pair -1`, then on a passed screen `python -m scripts.continual.native_batch early_pair 0 1 2 3` and `python -m scripts.continual.early_pair_score`. Primary collection and verification. CPU 391.22 s.
