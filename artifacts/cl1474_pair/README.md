# CL1474 · Learning the delayed arm across two deadlines

[Protocol](PROTOCOL.md) · [Readout and evaluator](../../scripts/continual/cl1474_pair.py) · [Supplementary controls](../../scripts/continual/cl1474_pair_check.py) · [Tests](../../tests/test_cl1474_pair.py) · [Results](results.json)

**Reject the learned motion prior.** On an unfamiliar queued arm, adapting its joint response reached both requested effects on 23 of 26 table movements versus seven frozen, 16 gains and no losses. Giving the second request only after the first deadline tied 23. Exchanging which recovery followed which approach achieved 24. A generic smooth prior with the same learned response also achieved 24 and reduced error in every history. These are prescribed motion tests. There was no ball in the feedback experiment and no evidence of winning, qualifying or retaining a game.

## Two effects per movement

Use the first inward public camera crossing of −1.50 m in y at speed below −1 m/s after a 40-tick exclusion. [CL651 carry](../cl651_fresh_motion/README.md) supplied 76 complete windows out of 78 crossings. Learn from measured five-joint changes from 267 ms before through 267 ms after the crossing. The first deadline is near approach and the second samples later motion. Neither is an event label. Include faults, never pad a missing recovery. The first command in [CL416](../cl416_pulse_feedback/README.md) used a single terminal effect and an assumed smooth distribution. [CL640](../cl640_follow_motion/README.md) stepped between short effects. Here estimate a joint-independent 16 × 16 second moment over observed changes as the prior shape of future reference increments. Retain its phase and relative amplitude, with 20% smooth shrinkage. Exchanging entire trailing halves by 38 windows leaves both marginal blocks unchanged.

Learn eight response coefficients per joint from observed two-tick changes in reference and encoder, constraining eventual gain to one. Start a new local ridge fit around these means with precision 32 per tap. At 30 Hz condition the current increment on the previous write and requested positions and one-exchange velocities at both remaining deadlines. Include residual motion from previous writes and the current encoder discrepancy, decaying the latter by half per exchange. Compute only a linear next-action readout. Round and bound increments, first differences of increments and absolute target to eight, eight and 34 counts. Retain feedback during each 16-exchange motion. Hold a further eight exchanges, then update the response from all 24 receipts. Current phase, deadlines and recent public receipts suffice for the readout. The unknown servo and its queue remain in the evaluator.

Set diagnostic requests from separate archived encoder movements in [CL641 carry](../cl641_follow_games/README.md) and [CL1442](../cl1442_renew_motion/README.md). Keep 26 of 27 table crossings, omitting one incomplete window. Use all 32 activated bounce records and exclude four inactive holds. The bounce goals concern only the three observed pitch axes. Table goals use five. Uniformly shrink 11 table and 19 bounce requests to fit the declared scale. All 58 requests differ. They supply the two measured effects up front, with no archived action sequence. This is assistance and the archived players had prior practice. The second set tests a switch in motion requirements, without claiming zero-shot ball control. Timings are fixed. Camera delay and joint coupling remain untested.

## What changed through use?

Each cell gives movements within tolerance and mean loss in counts. For each deadline average absolute position error plus twice absolute velocity error over axes. Require both losses ≤4. Average loss over the two deadlines, then movements in each history, then the four histories. Each receives 6, 6, 4 or 10 table requests, eight bounce requests, then the same table requests. Physical motion restarts at zero. There are four first requests per phase.

| Readout | First table | All table /26 | First bounce | All bounce /32 | Table revisit /26 |
|---|---:|---:|---:|---:|---:|
| Paired online | 1 (4.422) | 23 (1.637) | 3 (2.312) | 24 (2.142) | 24 (1.380) |
| Frozen or reset per movement | 1 (4.422) | 7 (3.853) | 2 (3.688) | 9 (4.216) | 7 (3.853) |
| Serial requests | 1 (4.529) | 23 (1.659) | 3 (2.229) | 27 (2.000) | 24 (1.387) |
| Exchanged recoveries | 2 (4.176) | 24 (1.577) | 3 (2.104) | 26 (2.080) | 24 (1.358) |
| Generic shape | 2 (4.012) | 24 (1.443) | 3 (1.583) | 29 (1.544) | 26 (1.249) |
| Generic shape and neutral response | 0 (5.883) | 22 (1.921) | 3 (1.667) | 29 (1.622) | 26 (1.234) |
| Paired, withhold bounce updates | 1 (4.422) | 23 (1.637) | 3 (2.312) | 23 (2.772) | 26 (1.009) |
| Paired, restart response per phase | 1 (4.422) | 23 (1.637) | 2 (3.688) | 30 (1.680) | 23 (1.637) |

Frozen and reset match exactly because the update occurs between movements. Restart per phase is an additional control. On the next four table requests per history, including only three in the shortest history, paired achieved 15/15 vs frozen 4/15. Its loss advantage over frozen remained 1.590 counts omitting its strongest history. The paired and serial first actions differed on eight requests. The paired advantage of 1.34% disappeared on omission, and first-deadline error rose from 1.236 to 1.241. Exchanged recovery and generic shape each preserved all 23 paired successes and gained the same first request of game 4 (zero-based).

On bounce the serial request reduced first-deadline loss from 2.881 to 2.307 and increased second-deadline loss from 1.403 to 1.693. All three serial gains and all five generic gains came in history four. Paired adaptation during bounce gained one movement versus skipping updates. On return it lost two to skipping, both on game 6, point 1 at ticks 201 and 430. Against its own initial visit it gained three and lost these two.

During the initial 16 table exchanges, paired vs generic averaged 1.00 vs 1.10 issued turns per joint and .90 vs 1.00 measured. Issued travel was 31.84 vs 31.05 counts and measured travel 21.65 vs 23.03. Third-difference norm divided by first-difference norm was .377 vs .432 issued and .622 vs .619 measured in sample units. Over the next eight held exchanges the encoder still traveled 9.65 vs 7.17 counts per joint. Fewer reversals alone cannot establish smoother or better control.

## What explains the losses?

These checks followed the failed screen and use the same requests. Applying both goals to the generic shape achieved 24, 29 and 26 across phases versus 24, 28 and 24 with serial requests. Initial loss fell 4.8% from 1.516 to 1.443, below the 10% screen. Generic shape frozen scored 11, 12 and 11. Updating during bounce improved generic tracking from 24 to 29 with no displacement. It preserved all 26 on return but raised loss from .969 to 1.249. Starting each phase at the initial table response scored 30 during bounce with loss 1.232. Learning the local response is useful. Carrying a mixed history can still cost precision.

Both switched histories began with a two-exchange queue. Cross changing it to one during bounce with changing gain and inertia. Keep requests, initial table training and original restored table body identical. Counts below are successes on bounce / subsequent table movements. History two had six table requests, history four had ten. Both had eight bounce movements.

| History and shape | Same body | Queue only | Gain and inertia only | Both changes |
|---|---:|---:|---:|---:|
| Second, learned | 8 / 6 | 7 / 5 | 7 / 6 | 8 / 6 |
| Second, generic | 8 / 6 | 8 / 6 | 4 / 6 | 8 / 6 |
| Fourth, learned | 7 / 10 | 3 / 10 | 8 / 10 | 0 / 8 |
| Fourth, generic | 6 / 10 | 5 / 10 | 7 / 10 | 5 / 10 |

On history four, the shorter queue alone reduced bounce tracking and both changes together erased it. On history two, the two changes together preserved all successes. The queue interaction depends on the particular body and requests. The next test should separate short-lived delay estimates from the persistent arm response, using actual receipts, before asking the two-deadline readout to act in play.

## Reproduction and cost

The main results pin the six archives, protocol, primary script and tests. For a checkout with results already present, the following commands validate those hashes, check 360 readouts with a separate dense covariance calculation (maximum difference 1.21 × 10⁻¹³), replay the generic control exactly and reproduce the supplementary comparisons. The second script prints results in phase order. Its supplemental intervention code is pinned here by SHA-256 `db1d4e29069d5c0b24781a03bfd3a9d3da7b6bbd7476fbe0d0978d13d039ecbf`.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_cl1474_pair.py
.venv/bin/python -m scripts.continual.cl1474_pair_check
```

To regenerate the primary file in a separate working copy without an existing CL1474 results file, run `.venv/bin/python -m scripts.continual.cl1474_pair` first. It creates the file exclusively. The original output SHA-256 is `3516e0fedbf4836f1cccab5138c9b2b72beca6561fa43871e8043bffc06469f4` and includes variable CPU time. The primary scorer used 22.20 CPU seconds and the supplementary checker 21.05. An earlier subset used 10.26 seconds. Five tests passed in the final run. Before scoring, the synthetic visibility fixture used a second request whose effects canceled after rounding. Reversing its requested final velocity exposed the expected one-count effect. No change to the experimental requests. CPU times exclude imports, tests and inspection commands.
