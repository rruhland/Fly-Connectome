# CL627 · One table experience before a first drop on the same altered body

[Protocol](PROTOCOL.md) · [Command layer](../../scripts/continual/drive_drop.py) · [Verifier](../../scripts/continual/drive_drop_score.py) · [Results](results.json) · [Tests](../../tests/test_drive_drop.py)

For each of four [CL624](../cl624_fresh_groups/README.md) streams take only the fourth table practice shot. Reconstruct the 17 possible gains per joint from its public starting reference, sent commands and encoder readings. The first two attempts ended in faults and the second two were legal returns. All four update without a reward condition. The rest of each table history, true strengths and other simulations are unavailable to the estimator. Check the reconstruction against the original stored modes.

Switch to a [CL603](../cl603_range_cross/README.md) development drop, retaining the same synthetic response per joint in the simulator. The command interface changes from 60 Hz rates to 30 Hz quantized increments of at most eight encoder counts. The first alignment write is shared, then the simulated interface scales, rounds and limits each five-joint request. The estimator gets delayed encoders and its own issued counts. It maintains possible setpoints, scores the new reading relative to the midpoint of the two previous held setpoints, then divides intended increments by mean estimated strength. It assumes approximately half of the last step has been observed. Each release starts with no bounce practice.

All moving arms retain the CL603 online movement controller with a table-trained joint inverse, a fitted vertical response and extra lateral steering. There is no supplied bounce target. Two simulated RGB cameras, wrist and external, run at 30 Hz each. Calibration, a surveyed tool, an assumed near-rest release and an initially suitable posture remain. Memory comparisons here concern the **extra gain estimator** only. In particular, cold still benefits from the earlier table skill. Only the online and frozen estimators receive the one additional practice attempt. No hardware was used.

| Interface on first drop | A | B | C | D | Flights | Early error in counts |
|---|---:|---:|---:|---:|---:|---:|
| Table estimate and updating | 11 | 6 | 16 | 8 | 41 | .175 |
| Table estimate frozen | 9 | 12 | 4 | 10 | 35 | .196 |
| No extra memory, updating | 10 | 12 | 16 | 13 | 51 | .300 |
| No compensation | 10 | 11 | 4 | 4 | 29 | .400 |
| CL603 without synthetic mapping | 7 | 9 | 16 | 1 | 33 | — |
| CL603 stationary | 2 | 2 | 2 | 2 | 8 | — |

**The additional memory transferred information, but failed the behavioral test.** Compute mean absolute differences between desired and applied increments on all five axes for 12 writes from the first movement, including idle writes. This measures how well each controller got its own request through the simulated interface. Actual encoder tracking and bounce outcomes are separate. The initial desired commands were identical across all four roles. On the first moving write the table estimate reduced mean count error from .60 to .20 on A and .40 to zero on B, both from failed table attempts. It also helped on C and tied on D. Over 12 writes it reduced error relative to cold in all four. Later requests depend on the evolving trajectory.

Against cold the additional experience gained one flight, tied once and cost six and five flights. Compared with freezing it, continued learning gained six pooled but lost four on the first rig and six overall after dropping the strongest case. There is no basis to promote the extra memory. The failures and successes happened on different arms and releases and do not establish how reward affects learning.

**Exploratory finding.** Starting with no extra motor estimate and updating during the drop gained 0, 1, 12 and 9 over no compensation. Drop C reached the six-second limit with 16 consecutive flights. Most of the gain came from the second rig. This comparison was not the primary test. Require a new panel and incorrect sensor associations before considering it evidence of transferable online adaptation.

All applied actions were reconstructed with current write-time encoders masked. Checks covered identical inputs to divergence, matching releases, the eight-count limit and the independent physical event record. In the table-initialized online tests, first movement commands were on tick 10 and detectable motion preceded the earlier paired impact by 35.42, 4.17, 6.25 and 2.08 ms. Cold had the same leads except for B at 37.50 ms. Motor p99 reached 10.69 ms with online memory and 23.92 ms cold under concurrent simulation. No modeled expiry. This does not establish enough time on real cameras or a real arm. Keep the [disconnected checks](../so101_first_drop/REAL_TRIAL.md).

Use CL524 settings with the same private simulation profile. The first launch stopped before simulation when the environment variable was absent. Verified the local file digest against CL603 and reran. Run `python -m scripts.continual.native_batch drive_drop 0 1 2 3`, then `python -m scripts.continual.drive_drop_score`. Primary implemented and verified the study. Recorded CPU time 538.49 seconds.
