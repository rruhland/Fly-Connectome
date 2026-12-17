# CL404 · Retrieving continuous movements matched later teacher counts

[Plan](PROTOCOL.md) · [Readout](../../scripts/continual/motion_attention.py) · [Training](../../scripts/continual/motion_attention_fit.py) · [Native trials](../../scripts/continual/motion_attention_trials.py) · [Audit](../../scripts/continual/motion_attention_score.py) · [Evidence](results.json)

Use 70 CL382 demonstrations from 32 launches disjoint from the 24 development launches used for testing. They include misses. Store the sequence of five motor commands with a public forecast and direction request. No poses, goals for individual joints, contact velocities or geometric adjustments enter retrieval. The assisted visual estimator still supplies the camera forecast. The robust history includes its earlier online optical corrections. Both histories use their own physical start states and queries throughout the matched test. One additional training set adds 1,050 hypothetical forecasts and queries the teacher for the movements. No additional simulation labels or legal outcomes for these augmentations.

At each cue retrieve the nearest 32 keys. Align each movement to the observed time to arrival by resampling integrated commands. Fit an affine model locally with Gaussian weights and a small penalty on slopes. The intercept weights can be negative. They predict all 46 command vectors as a single weighted sum across examples. This is a form of attention and local regression, without a trained transformer. The query comes once per approach. This is an imitation screen, with no active correction or learning from the player's own outcomes.

| Legal / stable | Robust opening | Robust later | Frozen opening | Frozen later |
|---|---:|---:|---:|---:|
| Assisted teacher | 23/22 | 34/28 | 22/19 | 24/22 |
| Affine aligned | 22/18 | 34/27 | 21/18 | 24/22 |
| Nearest, unaligned | 16/12 | 22/18 | 17/12 | 14/10 |
| Positive weighted average | 20/18 | 28/21 | 20/18 | 24/17 |
| Affine, no alignment | 19/16 | 32/25 | 18/17 | 18/14 |
| Original 70 only, affine aligned | 20/17 | 34/30 | 21/19 | 22/19 |
| Broken pairing | 0/0 | 0/0 | 0/0 | 0/0 |

**Passed.** Equal later totals hide four saves and four displaced wins in each history. The 70-example version saved five and displaced five on robust, saved four and displaced six on frozen. The additional labels gave small gains with mixed stability. Use the smaller version for live play. Alignment improved both later legal counts. Affine beat positive averaging on one history and tied on the other. The broken comparison rotates values while keeping the original key durations. It breaks both content and duration correspondence. The two histories overlap in their inputs. No qualification.

Median maximum per-axis difference in summed commands scaled by the joint stride through the teacher contact tick was .108 and .114 rad on later teacher contacts. This is an unclipped reference diagnostic, not measured tracking error. Computing a whole augmented readout cost .767 ms median, 6.870 ms p99 and 7.914 ms maximum on 151 examples excluding camera and forecast.

Under CL161 settings run `python -m scripts.continual.native_batch motion_attention_fit 0 1 2 3`, repeat for `motion_attention_trials` and run `python -m scripts.continual.motion_attention_score`. Training 9.55 CPU seconds and 9.17 s elapsed. Native trials 2,155 branches including stability, 78.53 worker CPU seconds in 35.79 s. Verified all original demonstration commands and reissued the learned actions. [Tests](../../tests/test_motion_attention.py)

Related work includes the [ACT implementation, lines 252–259](https://github.com/tonyzhaozh/act/blob/main/imitate_episodes.py#L252-L259), which weights predicted commands from overlapping predictions at the current time. This experiment instead weights demonstration histories for a single query. ACT uses gradient training. No ACT code or weights in the motor.
