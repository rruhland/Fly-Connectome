# CL1448 · Reduce pitch motion after an apparent lateral departure

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/pitch_coast.cjs) · [Simulation](../../scripts/continual/pitch_coast.py) · [Scorer](../../scripts/continual/pitch_coast_score.py) · [Results](results.json) · [Tests](../../tests/test_pitch_coast.py)

**The online player kept every powered score from [CL1442](../cl1442_renew_motion/README.md) and gained one on the livelier surfaces. It passed the reversal test there.** On the original surfaces measured rapid turns tied. The corresponding frozen player lost one previous win. **Reject the fixed alert for deployment.** [CL1452](../cl1452_edge_forks/README.md) verified losses under a modest change to the reported lateral position.

## Active intervention

After the first table observation in an episode beyond 76 mm from the projected stationary center, reduce each previous pitch step toward zero by at most four counts per exchange whenever the renewed readout is active. This limit follows the existing incremental bound. The resulting target can remain away from neutral. No explicit return stroke, expiry extension, change to the opening motor or use of actual contact time. The alert is a programmed diagnostic rule. The underlying controller uses previous bounce practice and an initial arm response from table tennis.

Retain [CL1442's paired conditions](../cl1442_renew_motion/README.md). In each row 32 releases activated and four waits stayed inactive. Compare consecutive hits from the second encounter with upward paddle speed above 50 mm/s and rise of at least 45 mm. Initial offers in the online and frozen comparisons matched exactly.

| Surface and profile | Total | ≥1 / ≥2 / ≥3 / ≥4 | By setup | First offers | Before / changed / restored | Alerts / eligible |
|---|---:|---|---|---|---|---|
| Livelier online | 42 | 21 / 14 / 7 / 0 | 5, 7, 14, 16 | 1, 3, 1, 2 | 15 / 14 / 13 | 26 / 19 |
| Livelier frozen | 40 | 20 / 12 / 7 / 1 | 5, 7, 15, 13 | 1, 3, 1, 2 | 16 / 10 / 14 | 26 / 19 |
| Original online | 25 | 17 / 7 / 1 / 0 | 4, 2, 6, 13 | 1, 0, 0, 2 | 9 / 9 / 7 | 17 / 14 |
| Original frozen | 19 | 15 / 4 / 0 / 0 | 5, 2, 3, 9 | 1, 0, 0, 2 | 6 / 7 / 6 | 17 / 14 |

There were no contacts after any unperturbed alert. Score changes against CL1442 came through the altered history of earlier offers. On livelier surfaces online 142035 improved and frozen 142025 improved. On the original surfaces frozen 142029 fell back. Relative to the single-period online player, powered scores went from 33 to 42 and 24 to 25. The online median remained one on both panels. Raising the rise criterion to 50 mm leaves 41 and 22.

**Online learning against the same motor frozen.** On livelier surfaces, three releases gained and four lost, including loss of the only four-hit run. The net gain of two came from a gain of three in the fourth setup and a loss of one in the third. On the original surfaces six gained and one lost. The extra hit in the learning advantage relative to CL1442 on this panel reflects the loss by the frozen control. The frozen condition holds the arm profile fixed and preserves camera adaptation.

## Motion under closed feedback

Columns give the intervention and CL1442 on the same profile and matched exposure. Measured travel covers the following 133 ms. Shorter travel can result from holding the target earlier. It does not establish a return to neutral.

| Profile | s | Issued rapid turns/s | Measured rapid turns/s | Travel | Issued jerk/speed | Measured jerk/speed |
|---|---:|---|---|---|---|---|
| Livelier online | 29.53 | 1.354 / 2.066 | .779 / .948 | .794° / 1.406° | 578 / 573 | 516 / 517 |
| Livelier frozen | 29.30 | 1.229 / 1.809 | .683 / .853 | .557° / 1.386° | 521 / 521 | 513 / 515 |
| Original online | 23.07 | 3.598 / 4.292 | 1.214 / 1.214 | .430° / .578° | 661 / 670 | 559 / 554 |
| Original frozen | 21.63 | 3.051 / 3.559 | 1.294 / 1.294 | .554° / .797° | 626 / 624 | 531 / 531 |

Against the older single-period controller on the livelier online panel the new controller still has higher issued and measured rates (1.251 vs .834 and .695 vs .626 on 28.77 matched seconds). Time differs between pairings. A full trajectory comparison should include restoration and the next attempt. The alert relies on a stationary camera reference [shown sensitive to bias](../cl1449_edge_bias/README.md).

Run `python -m scripts.continual.native_batch pitch_coast 0 1 2 3` and repeat in groups of four through slot 15. Run `python -m scripts.continual.pitch_coast_score cl1434 vision` separately for each of cl1434, cl1420 with vision, frozen. Finish with the scorer without arguments. CPU 689.42 s generation and 153.03 s replay and scoring excluding repeat work.
