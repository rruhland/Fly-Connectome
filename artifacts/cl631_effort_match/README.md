# CL631 · The speed association fails an effort comparison

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/effort_match.py) · [Calibration summary](calibration.json) · [Verifier](../../scripts/continual/effort_match_score.py) · [Evidence](results.json) · [Tests](../../tests/test_effort_match.py)

[CL630](../cl630_drop_components/README.md) showed that a table-derived relation between ball and paddle velocities beat shuffled training pairs on each release. Shuffling reduced the slope magnitude from .05230 to .00355. To test whether current speed matters, keep the table slope, lateral steering, joint learning, timing, camera estimator and initial posture. Change which speed drives the vertical channel. There is no explicit bounce target.

On 596 active reads from the four CL630 updating records, downward speed estimates had mean 1.8012 and RMS 1.8199 m/s. Set a constant equal to that RMS or reflect current speed around the mean with a floor at zero. Both match the original RMS drive on calibration inputs to within numerical precision. Only these two controls receive calibration from previous drops. First holds the first speed forecast of its own drop. The original and first have table experience only. Each trial starts independently. The unchanged controller updates the joint inverse within each trial.

| Consecutive qualifying flights | Left low | Left high | Right low | Right high | Sum |
|---|---:|---:|---:|---:|---:|
| Current approach | 16 | 6 | 15 | 3 | 40 |
| Constant | 17 | 9 | 13 | 3 | 42 |
| Reflected | 16 | 8 | 15 | 11 | 50 |
| First speed | 17 | 3 | 15 | 7 | 42 |
| Stationary | 3 | 2 | 2 | 2 | 9 |

The current speed law did not beat any active control in aggregate. First matched its initial command and then diverged at ticks 24, 40, 48 and 32. Reflected tied on both lower drops and gained two and eight on the higher drops. All active left low runs and right low first reached the six-second limit. Flight count and sustained time differ. The original lasted 6.00, 3.12, 5.97 and 1.75 seconds. Constant lasted 6.00, 3.95, 5.87 and 1.50.

**Limit the interpretation.** This supports the value of some vertical effort. It does not uniquely support the learned speed dependence or establish reflection as a skill. Actual inputs diverge. Original axial RMS varied from .0888 to .1259 m/s across trials vs constant .0952. On right high, reflected scored 11 with axial RMS .0937 vs the original's .1259, yet issued 2.73 RMS joint counts per axis per write vs 2.17. Matched readout effort on the same calibration history cannot equalize physical effort in different closed loops.

Releases at .211 and .299 m also differed in velocity, actuator and object physics. First forecast speeds were about 1.88 and 2.30 m/s. Both low starts had three stereo position estimates before first motion. Left high had one and right high zero. The height contrast is confounded with visibility. The [stationary follow-up](../cl633_wrist_pitch/README.md) isolates this sensing problem. Detectable pre-impact encoder changes vs stationary led contact by 14.58–16.67 ms. No hardware tests.

The verifier masked current write-time encoders, reissued the action stream, checked equal prefixes and independently scored events. Use CL524 settings with the same private simulation profile. Run `python -m scripts.continual.effort_match -1`, `python -m scripts.continual.native_batch effort_match 0 1 2 3` and `python -m scripts.continual.effort_match_score`. Primary implementation and verification. Recorded trial and verification CPU time 665.94 s.
