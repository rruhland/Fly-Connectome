# CL418 · Practice struggled when the recovery stopped anticipating the next ball

[Plan](PROTOCOL.md) · [Recovery replay](../../scripts/continual/continuation_capture.py) · [Learning](../../scripts/continual/continuation.py) · [Native practice](../../scripts/continual/continuation_trials.py) · [Audit](../../scripts/continual/continuation_score.py) · [Full reissue](../../scripts/continual/continuation_replay.py) · [Results](results.json) · [Tests](../../tests/test_continuation.py)

The independent initial_skill reviewer proposed practicing the continuation of a changed recovery and comparing gradual expansion to equal-cost direct practice. The primary tested a narrower prerequisite on CL377's twelve selected hard shots. Six were ordinary wins lost after changing recovery. Six were low balls previously rescued by a future-informed teacher in CL375. The teacher has information a live learner cannot have.

Reissue from the original serve through the previous arm shot. During recovery mix the successful command sequence and the common recovery at one third, two thirds or completely common. Simulate every command. All 36 preceding movements preserved the previous award and rival contact and passed sampled clearance. Start practice at the recorded time of the first incoming packet. Camera observation times are taken from the original games. This cannot verify perception after changing the preceding movement.

Each schedule gets three rounds on each case. Each round tries a center, 20 paired changes and one fitted response. The ten parameters adjust five joint targets and their change near intended arrival. Compare the measured joint angles and four times their change over one tick to the successful movement, ending one tick before rounded arrival. Fit a local response with centered differences and take a bounded regularized inverse step. Carry this change into the next round. Gradual increases the common fraction each round. Direct uses the fully common state in all rounds. Select by nominal legal return then endpoint error among all attempts in the final condition, keeping ±1 mm results private.

| Common recovery | Contact / 12 | Prior legal / 6 | Low legal / 6 | Stable low | Median endpoint error |
|---|---:|---:|---:|---:|---:|
| Unmodified | 9 | 0 | 0 | 0 | .469 |
| Direct practice | 8 | 1 | 1 | 1 | .424 |
| Gradual practice | 8 | 1 | 1 | 0 | .455 |

**Stop.** Both schedules recovered the same two cases. Even in hindsight, only one of the twelve had a stable direct practice attempt in the final condition. Gradual practice found at least one legal attempt on 11 of 12 cases at both intermediate stages, then only two when the successful recovery was removed. On the low cases, even the second stage still contained one third of a different recovery selected with future knowledge for each shot. This evidence cannot distinguish a poor common pose from limited authority in the ten practiced coordinates. This is a training feasibility result with privileged timing, successful targets and repeated simulator states. No streak or online learning claim.

All four selected successes were replayed from serve under each offset. The twelve outcomes agreed with the short native evaluations, and no clearance guard fired. On 15374 leg 2 both arms lost both offsets. On 15710 leg 1 direct survived both and gradual lost the downward offset. Reissues use identical rival contact events after canonical serialization, including the shifted tests where the ball changes following that contact.

The first capture truncated the tail of the reference path. A baseline mismatch stopped the comparison. Recapture extended the references through the entire 46-command window. Some trials terminated before the final sample, including the unmodified miss on frozen 3092 leg 2. Record nulls for missing observations and keep their failures. Omit incomplete pairs from the fit, skip a step if the center is missing, and assign missing endpoints a penalty of 99. Verify the original two-tick measurement on every baseline and the one-tick measurement wherever present. The scorer checked that no missing endpoint received credit.

Under CL161 settings run `python -m scripts.continual.native_batch continuation_capture 0 1 2 3`, repeat for `continuation_trials`, run `python -m scripts.continual.continuation_score`, then use the batch command with `continuation_replay`. Capture and 2,522 native branches cost 153.81 worker CPU seconds. Full replays cost another 61.79. Excludes interrupted runs, compiler launches and scoring.
