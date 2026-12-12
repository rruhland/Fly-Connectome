# A second look at deep shots

**The arm still has time to change its stroke after six control ticks.** With individual practice on each incoming ball a native teacher found 38 legal returns in 49 attempts at both decision times. The best direct readout after six ticks returned four of the 18 held shots. The learner still struggles to choose a finish it can execute on a different ball.

These are historical development shots in simulation. The 31 training arrivals and 12 held arrivals come from different blocks of [TT2102](../tt2090_depth_geometry/README.md). Six more held arrivals come from the varied opponent in TT2081. The first public packet flagged every example. Training and held launches have disjoint identifiers and physical fingerprints. Earlier work already examined held outcomes. No new qualification starts were spent.

## How long can the arm wait?

[TT2130](summary.json) used isolated native flight from actual table separation as a diagnostic reference at y = −1.53 m. Fit a linear correction to the TT1730 camera projection on the 31 only. The error is the Euclidean norm of lateral and vertical errors in mm and timing error scaled by 65 mm per 60 Hz tick. It measures the forecast at a fixed plane. The paddle can contact the ball elsewhere.

| Observation tick | Median raw on 18 | Median corrected | Corrected 90th percentile | Median ticks left to plane |
|---|---:|---:|---:|---:|
| 0 | 62.56 | 12.08 | 18.48 | 14.98 |
| 4 | 34.84 | 9.04 | 15.60 | 10.98 |
| 6 | 27.89 | 9.38 | 16.41 | 8.98 |

At tick four the improvement came from the six varied shots, 16.99 to 11.05. On the 12 it went from 8.89 to 9.04. No packet used here followed the historical arm contact.

[TT2131](../tt2131_response_window/summary.json) added three commands on a single axis to the camera-driven TT2034 rise. Over 20 options per time, the median maximum paddle movement just before the earliest contact or plane crossing was 59, 65, 38, 22, 4 and 0.25 mm at offsets 4, 6, 8, 10, 12 and 13. Even picking an option in hindsight or keeping the original stroke covered only 3, 3, 5, 2, 2 and 2 of 18 respectively.

[TT2132](../tt2132_delayed_stroke/summary.json) switched to known winners after six neutral rise commands. Copying remaining joint rates preserved zero of 29 wins. Pursuing the original reference sequence preserved six of the earlier 23 and none of the later six. The next test practiced the finish from the state the arm actually reached.

## Practice the finish from each preparation

[TT2133](../tt2133_practice_after_prefix/summary.json) tested 96 teacher proposals per shot and 16 additional perturbations of the chosen adjustment. It reissued the existing onset choices on 37 cases. [TT2134](../tt2134_learn_preparation/summary.json) fit the first six commands to the earlier 23 winners and repeated delayed practice. Both use the original camera estimate for posture and time. Entries count legal outcomes with stable outcomes in parentheses. Stability means at least 12 of 16 perturbations were legal too.

| Teacher | Earlier 31 | Fourth block 12 | Varied 6 | Total |
|---|---:|---:|---:|---:|
| Onset | 23 (12) | 9 (8) | 6 (2) | 38 (22) |
| After six ordinary rise commands | 22 (10) | 11 (5) | 5 (3) | 38 (18) |
| After six learned commands | 19 (10) | 9 (2) | 6 (2) | 34 (14) |

[TT2135](../tt2135_delayed_transfer/summary.json) learned a single direct motor prediction from prior winners of the same preparation. It fit either the ten motion parameters or reference changes mirrored and aligned to the estimated contact time. The body measurement is from the current simulated preparation. The second camera observation is archived and may change with live occlusion. The forecast correction in TT2130 is diagnostic only. The second camera feature here is the change in raw projected flight. Each entry gives awards on the 12 and six separately.

| Preparation and target | Onset only | Extra body | Extra camera | Both |
|---|---|---|---|---|
| Ordinary, parameters | 2 + 0 | 2 + 0 | 2 + 1 | 3 + 0 |
| Ordinary, references | 2 + 1 | 2 + 0 | 2 + 1 | 2 + 0 |
| Learned, parameters | 2 + 0 | 0 + 0 | 2 + 0 | 0 + 0 |
| Learned, references | 3 + 1 | 3 + 1 | 4 + 0 | 2 + 0 |

Unadjusted was 0 + 1 in both cases. No model achieved three plus two. No late feature improved by two over matched onset alone without hurting a group.

[TT2150](../tt2150_shared_finish/summary.json) optimized one shared adjustment to the camera-conditioned finish across all 31 shots. Starting from the mean of earlier solutions and giving partial credit for closer misses reached six training wins. The binary-only update picked the same movement. Zero initialization reached four. All three returned 1 + 0 on the held sets, the same total as the mean alone and the unadjusted stroke. Stop this approach.

## Rapid opponent

[TT2140](../tt2140_rebound_search/online/protocol.json) changed proposal pace and coarse search to favor vertical changes before spending native checks. It kept the timed arm reach requirement and depth handling. [TT2141](../tt2141_rebound_audit/summary.json) audited 3,633 commands on 12 historical online starts, scores 2, 3, 1, 3, 1, 2, 1, 2, 1, 2, 0, 4. Median two, one zero, partner 22/22. The learner won 11/12 openings and 11/22 replies. One no-playable-feed replacement followed the inherited schedule. Every counted streak ended in an arm fault.

Measured bounce x spanned −0.274 to 0.282 m, depth 0.415 to 1.249 m, pace 2.42 to 5.45 m/s, angle −14.91 to 11.48 degrees and upward speed 2.00 to 3.43 m/s. These are extrema on 22 arrivals. The learner returned 9/15 multi-change and 3/6 consecutive multi-change balls. One reply repeated within all five thresholds. It won 2/3 high contacts, 3/10 wide, 0/8 optically low, 1/8 deep. Five deep failures were rim hits and two struck the back. Groups overlap.

Across 14 searches with rebound targets, 896 simulated alternatives passed impact and bounce. Of 375 with a predicted change of at least 1 m/s, **one** survived the reach checks. Overall 49 qualified. Four searches reverted to the previous opponent routine. The delivered change on 12424 leg two was 1.0195 m/s and the learner lost it. The pilot required two such changes. Keep this opponent experimental.

[TT2142](../tt2142_rebound_support/summary.json) replayed every command with an observer on candidate checks and matched every event history. Only 56 of the 374 rejected large changes had geometric support in TT256 or TT261 when timing and velocity bounds were omitted. TT261's separate high region, omitted from TT1180's three outer sectors, added zero timed opportunities and had just three geometric matches. TT273 retained its full screen throughout. This does not prove the other paths are physically impossible. Future proposals should aim at a supported intersection earlier in the search.

## Reproduction

Use the checkout's virtual environment with `PYTHONPATH=.:src`, one BLAS, LP and OpenMP thread and `MUJOCO_GL=egl`. Run `.venv/bin/python -m pytest -q tests/test_tt2130_deep_observations.py`. Tests check file hashes, rederive held joint commands and reproduce summary statistics.

For full regeneration in a separate checkout with these output directories absent, invoke each matching module as `.venv/bin/python -m scripts.experimental.<module>` in separate processes.

- TT2130 takes no arguments. TT2131 uses `design`, `run SLOT` for slots 0–2 and `combine`. TT2132 takes no arguments.
- TT2133 then TT2134 each use `design`, `run SLOT` for 0–3, then `report`. TT2135 uses `design`, `run original`, `run learned` and `report`.
- TT2140 uses `design`, `play 3`, `witness`. TT2141 takes no arguments. TT2142 uses `design`, `run SLOT` for 0–3, then `report`.
- TT2150 uses `design`, `run ROLE` for both, wins and zero, then `report`.
