# Rapid table tennis with more varied depth

The most informative failure was six deep arrivals. **All six were detectable at onset and touched the paddle. None went back legally.** The selector used the ordinary stroke on all six. Four departures traveled toward the arm. The direct rise alone on its own six deep arrivals missed four outright. Different roles can lead to different trajectories.

## Two physical partners on the same openings

Both series reuse TT2054's 12 historical starts and initial memories in order. Each game continued through actual arm failure. Legal returns survive opponent misses, with zero credit for re-serves. All roles use TT994 for serves. The online selector updates from the chosen stroke's result across starts. Frozen disables selector updates only. Prior uses ordinary throughout, direct uses the learned TT2051 rise on all earned shots and initial uses program 40 there. No player observes opponent requests or simulator state. All results are simulation development data.

| Role | TT2070 total / median | TT2081 total / median |
|---|---:|---:|
| Online | 32 / 2 | 20 / 2 |
| Frozen selector | 34 / 3 | 20 / 2 |
| Prior | 19 / 1 | 18 / 1 |
| Direct | 25 / 2 | 19 / 1 |
| Initial | 21 / 1 | 13 / 1 |

One immediate failure per role in each series. [TT2071](../tt2071_guard_audit/summary.json) audited 20,481 commands. Wide defense recovered the historical escapes on 7267 and 4537. On 7267 the online player returned the recovered shot and lost the next. That ended the streak at three and removed two later serves from the original ten. The partner replied 32/32 online and 130/131 across roles, missing on 14180 with the initial stroke. The edge bounce remained counted. Online scored 21/32 on earned shots and 9/12 on consecutive multi-change arrivals. No earned bounce reached 1.10 m depth.

[TT2080](../../scripts/experimental/tt2080_varied_depth.py) changes the physical opponent. The original proposal distance spanned 0.19 to 1.08 m beyond the net, although actual bounces can depart from the proposal. The new family samples deep targets at 1.145–1.28 m, ranks approximate landings and checks paddle travel, physical impact, timed arm support and table bounce. A separate draw requests higher arcs. Ordinary draws keep the original behavior.

[TT2082](../tt2082_depth_audit/summary.json) audited 16,059 commands. The partner answered 20/20 online and 90/90 over all five roles, which share openings. The online path had six actual deep shots on seven requests. The fallback was short and returned. Two of four arc requests reached arm contact at least 1.25 m high. No successive post-bounce upward speeds differed by 1 m/s, so the partner **failed** its prespecified vertical variation requirement.

| TT2081 online changes from the last ball in the same point | Arm returns / received |
|---|---:|
| Lateral position ≥0.24 m | 3/10 |
| Depth ≥0.25 m | 2/8 |
| Pace ≥0.90 m/s | 8/16 |
| Heading ≥15° | 5/7 |
| Spin vector difference ≥20 rad/s | 6/11 |
| At least two of position, depth, pace, heading and rise | 8/17 |
| Consecutive such changes | 2/8 |

Every receipt changed on at least one of the five axes. Median interval between opponent contacts was 1.67 s. The player returned 9/20 earned arrivals, including 1/7 projected low and 3/6 wide. TT1781's uncalibrated public cue detected all six deep arrivals with zero false positives at least eight controls before bounce. Four failures were classified as rim and two as backward. Neither partner established an online advantage over frozen.

## Learning controls

[TT2072](../tt2072_credit_transfer/summary.json) used 26 launch splits on 204 earlier arrivals to learn how the chosen reward residual should change both scores on a different launch. On 142 archived arrivals it returned 84, against 85 frozen, 83 original, 84 permuted, 83 wins only, 86 losses only and 87 cold. Stop this transfer rule.

[TT2073](../tt2073_protect_centers/summary.json) checked a discrepancy between the TT2051 comment and code. It doubles the best ranked example. The center was absent from the final top five on 49 of 86 legal centers. Explicit protection returned 84/142, tying the original. Extra emphasis on central contact reduced rim faults from 23 to 19 but increased misses from 16 to 18 and returned 83.

[TT2074](../tt2074_phase_practice/summary.json) spent eight of 17 native practice attempts per round reissuing four choices one tick early and late. It returned 88/142 vs 84 original and 77 with only nine nominal probes. Eight saves, four losses vs original. It returned 38 vs 36 on a separate 71 and won at all three timings on 69 vs 68 of 142, but returned 7 vs 8 of 11 successive multi-change arrivals. Keep the original. These are archived tests.

## Deep-shot practice

[TT2083](../tt2083_depth_cuts/summary.json) reproduced the original awards, touches and departure velocities at all 20 onset snapshots. The 61 earlier movements offered at least one solution on 5294, 10950 and 14535, none on 4537, 14180 and 2784. Movement 54 covered two. These counts use an oracle and alternative shots can change the next arrival.

[TT2084](../tt2084_deep_block/protocol.json) applied the same onset cue to 346 earlier archived arrivals. Fifteen triggered. Each of three starting policies received the same five rounds of 24 candidate adjustments. One adjustment to posture, ramp and timing was shared across the 15. Success count ranked first and the teacher's average cost rank broke ties. All 20 later arrivals are disjoint by launch and release, with six alerts. The six were used to diagnose the failure before this study.

[Results](../tt2084_deep_block/summary.json) were weak. Starting from learned, initial and zero offsets gave 3, 1 and 0 wins on the 15 before practice, then 5, 5 and 4. On the six historical test cases those same initializations scored 0, 0 and 1 before, then 1, 0 and 0. Only the adjusted learned stroke returned 5294. No policy passed the two-return gate.

## Reproduction

From the checkout root, set `PYTHONPATH=.:src`, `MUJOCO_GL=egl` and one thread for BLAS, OpenMP and LP. Run `.venv/bin/python -m pytest -q tests/test_tt2070_guard_games.py` to check pinned inputs, archived replays, choice reconstruction, feedback censoring and training from saved practice outcomes.

For full regeneration use an isolated copy with the new result directories absent. Run the modules in `scripts.experimental` using `.venv/bin/python -m`. For each of `tt2070_guard_games` and `tt2081_depth_games`, run `design`, then `play ROLE 0` and `witness ROLE` for each listed role in separate invocations. Run `tt2071_guard_audit` after TT2070 and `tt2082_depth_audit` after TT2081. Run TT2072, TT2073 and TT2074 without arguments in order. Run `tt2083_depth_cuts capture` and `tt2083_depth_cuts paired` in separate processes before `tt2084_deep_block`. Pin hashes in regenerated reports can change with run timing.
