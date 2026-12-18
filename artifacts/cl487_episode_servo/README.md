# CL487 · Conditioning continuous joint commands on whole attempts

[Plan](PROTOCOL.md) · [Learner](../../scripts/continual/episode_servo.py) · [Verifier](../../scripts/continual/live_revision_score.py) · [Evidence](results.json) · [Tests](../../tests/test_live_revision.py)

Use 372 distinct movement records from CL349 center and frozen and CL384 empirical, robust and frozen. Several records share the same launch. Include the unsuccessful ones. Each contains the public forecast recomputed at the cue, direction, reward, measured joint sequence and actual commands before recovery. The prior controllers that provided demonstrations were assisted. The new motor calls no teacher. Keep the CL463 direction selector, cue and recovery. No CL486 revision.

On each approach retrieve up to 48 close examples, align them to the public forecast and refit a local affine prediction each cycle. The query asks for the five joint rates corresponding to the actual measured arm state and a successful outcome. A failure participates in estimating slopes rather than supplying an invented corrective label. Append every completed offer when its award or fault is available. The terminal fault of the last game is not consumed. The movement library grew by 79 records. This predictive association can confuse the effects of a motion and the difficulty of the offer.

**Close this readout.** Full play changed all 24 histories, with seven longer and ten shorter. Total 56 vs 60 on [CL463](../cl463_reply_value/README.md) original, median two each, best six vs eleven. Opening wins on 10556 and 4732 displaced a win on 8413, reducing zeros from four to three. First / second halves 33 / 23 vs 39 / 21. Policy p99 1.81 ms. No effect of ongoing updates established because the overall screen failed before ablations. Reissued all commands and verified the native events and scores.

Use CL463 settings. Run `python -m scripts.continual.native_batch episode_servo 3`, repeat with 7 and run `python -m scripts.continual.live_revision_score --servo`. Primary, 270.65 worker CPU seconds in 190.70 + 111.03 elapsed.
