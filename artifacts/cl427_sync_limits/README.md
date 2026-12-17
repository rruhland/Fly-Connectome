# CL427 · The arm learned camera timing within a swing

[Plan](PROTOCOL.md) · [Corrected controller](../../scripts/continual/sync_limits.py) · [Baseline checks](verified.json) · [Opening audit](../../scripts/continual/sync_openings.py) · [Matched opening results](openings.json) · [Live comparison](results.json) · [Test](../../tests/test_sync_limits.py) · [CL426 shared measurement and verification](../cl426_visual_sync/README.md)

Correct the way the direct controller responds to joint limits. When the inferred delay changes, compare the movement already issued with the feasible quantized prefix of the new movement. Spread this correction over subsequent controls by applying a quarter of the remaining discrepancy each step. The discrepancy decays even when another command clips, so full repayment is not guaranteed. With constant timing, reissued exactly the CL425 arrays for 136 arrivals × three settings × 46 commands. Median peak difference between the unclipped and issued cumulative request was .207 rad across these settings. This confirms substantial scope for the CL426 error.

The first attempt at exact comparison detected rounding at about 1e−16. Keeping the quantized destination as the internal reference fixed it. A live assertion then caught the existing recovery routine overriding the reference. Once recovery takes over, stop computing unused movement commands. Reran all fixed timing checks and live games. Retain the CL426 protocols, sixteen CL407 launch IDs, four policies and camera queues. No outcomes from CL426 trained the repaired player.

| Controller | 100 ms | 50 ms | 0 ms | 100 ms again | Total | Median | Immediate failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| Carry | 10 | 9 | 9 | 8 | 36 | 2 | 1 |
| Reset each game | 10 | 9 | 8 | 8 | 35 | 2 | 1 |
| Fixed at 50 ms | 7 | 9 | 2 | 2 | 20 | 1 | 5 |
| Latest informative pair | 8 | 9 | 14 | 8 | 39 | 2 | 2 |

**Within-game learning passed. Carry failed.** Both adaptive memory lengths recovered four openings without losing any relative to fixed. Reset retained a twelve-return advantage after removing its largest paired gain. Against resetting, carrying gained one return in total, zero after removing the largest paired gain. It never changed the set of opening wins. The latest-pair comparison includes a weak preference for the previous estimate and keeps it between observations, including across games. Five of its extra returns over carry came on a single start.

The first matched cues had correct age on 12/16 for carry and 4/16 resetting. Carry got all twelve openings after a start in the same condition right in timing, and none at block entry. Reset caught up within 12 cycles on every opening. Carry took up to 16 cycles. First commands changed in 11/16 pairs, but no joint moved .10 rad farther than reset by cycle 16. Verified identical observations and delivered paddle rays up through the first difference. Over all approaches the carry estimate was correct at 48/52 cues and 52/52 after sixteen cycles. These later cues depend on the shots each arm earned.

The carry player contacted 29/36 later arrivals and returned 21. The rival answered all 36, including 29 changes across multiple axes and 13 repeated changes under CL213. None of the 64 games required a replacement serve. On start 10556 reset lost after three returns when the ball struck the camera foot. Replay matched the public history, encoder readings, referee events, placements and streak counts. The audit reconstructs timing from the logged public optical coordinates, without regenerating RGB.

Carry policy median .185 ms, p99 1.064 ms, three of 5,571 calls late. Full loop under concurrent rendering p99 58.94 ms and 1,751 late. Measured simulation throughput cannot support a hardware claim. These runs still use acquired demonstration paths, known lens intrinsics, an earlier body model, assisted tracking, cue and recovery. No ordinary qualification claim.

Independent reviewer acquisition_contrast checked the implementation and pointed out that delays used different phases in a four-tick camera cycle. The estimator uses motion differences and never decodes cadence. The [replication](../cl428_shared_frames/PROTOCOL.md) uses multiples of four so all phases agree. The reviewer also recommended the matched opening and delivered-image checks.

Run in CL161 settings with `PYOPENGL_PLATFORM=egl`. Use `python -m scripts.continual.sync_limits -1`, then `python -m scripts.continual.native_batch sync_limits 0 1 2 3`, repeat for 4 5 6 7, then `python -m scripts.continual.sync_limits 8` and `python -m scripts.continual.sync_openings`. Successful live and replay workers used 869.13 CPU seconds in 194.52 and 102.38 seconds elapsed. Excludes interrupted runs, standalone audits and compiler subprocesses.
