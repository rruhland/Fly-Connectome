# CL1455 · Can an earlier arm teach the effect of a single pitch write?

[Protocol](PROTOCOL.md) · [Response](../../scripts/continual/pulse_transfer.py) · [Replay](../../scripts/continual/pulse_transfer_score.py) · [Tests](../../tests/test_pulse_transfer.py) · [Results](results.json)

**Reject transfer.** With experience from the target arm, the table estimate improved on its frozen version on all 15 scored offers. A generic response with the same timing adaptation beat the table estimate on 10 of 15, including every opening offer. Neither donor passed the 10% screen. Preserve the acquired inverse.

## The comparison

Use [CL723](../cl723_motion_forks/README.md) archived changes relative to the [CL722](../cl722_desk_memory/README.md) reset player. Of 160 possible forks, 138 changed a reference. Exclude 30 with multiple changes and 15 isolated edits with unequal pitch changes. All remaining 93 change the three pitch targets together by four counts (0.35156°) for one interval with identical prior readings and later targets. They span 15 offers in four histories. Offer 72210 never activated. This is a selected sample where the later bounds permit exact restoration. A controller cannot assume eligibility in advance.

Use the [CL1316](../cl1316_action_effect/README.md) Ready tangent to translate pitch changes to a scalar vertical request. Fit a piecewise linear step response by ridge regression on measured vertical increments over actual elapsed time. Each history receives a separate prior from six [CL930](../cl930_pace_games/README.md) openings, keeping all 60 Hz writes. Two openings had only 102 and 34 readings, so use those whole openings and 120 each elsewhere. An initial length assertion stopped before scoring. The Desk prior uses acknowledged changes from public Desk 65 recordings 51–58. It is shared across histories. The target simulator used a fit on 41–50 from that same arm, so this comparison favors related data.

Keep the prior separate. At each query average four shifted versions, fitting around each with equal precision and weighting by the evidence in the original arm's completed intervals. No branch feeds back into the fit. Predict a changed write and its cancellation 33⅓ ms later. The future shared commands cancel in this linear model. The target is the **difference** in successive 33⅓ ms mean vertical velocities through 200 ms, calculated from archived encoder-derived height. This omits blade vibration. Unknown initial pose offsets vanish under differencing, but a changing initial tracking error can still bias the fit.

## What transferred?

Mean absolute errors in mm/s, averaged within each edit then offer. First edits include both signs when eligible at the earliest index. Openings are first offers per history. Frozen mixtures were added after the initial run to hold delay averaging constant while removing all updates.

| Prior and update | All 93 | First edits 19 | Opening offers 4 | Later offers 11 |
|---|---:|---:|---:|---:|
| Table with delay learning | 12.60 | 15.18 | 17.52 | 10.81 |
| Desk with delay learning | 11.54 | 12.74 | 13.34 | 10.89 |
| Generic with delay learning | 11.88 | 13.21 | 15.01 | 10.75 |
| Table frozen mixture | 22.83 | 24.28 | 23.96 | 22.42 |
| Desk frozen mixture | 13.21 | 14.54 | 13.93 | 12.96 |
| Generic frozen mixture | 14.12 | 15.42 | 15.05 | 13.78 |
| Table fixed, unshifted | 30.82 | 30.77 | 31.74 | 30.49 |
| Desk fixed, unshifted | 17.89 | 17.12 | 18.53 | 17.65 |
| Generic fixed, unshifted | 23.34 | 24.54 | 23.78 | 23.18 |
| Local updates from generic, unshifted | 13.14 | 15.54 | 19.67 | 10.77 |
| Same, reset per offer | 17.22 | 23.95 | 19.67 | 16.33 |
| Zero effect | 14.02 | 15.56 | 15.26 | 13.56 |

With delay learning, Desk beat generic on three openings but lost 10 of 11 later offers. Dropping each donor's strongest history leaves a summed gain over adaptive generic of −9.47 for table and +2.11 for Desk. On 54 lifts and 39 lowerings, adaptive table gave 13.61 and 10.88 vs generic 12.56 and 10.72. The main transferable result here is weak. There is stronger evidence for fitting **local** experience.

## Why the interval matters

Additional diagnostics on the unchanged predictions. At 33–67 ms, even fixed generic got the sign right on all 92 changes of at least 10 mm/s. Adaptive table got 91. At 100–200 ms adaptive table and adaptive generic each got 89 of 181. Over all intervals they got 219 and 218 of 343. These are correlated windows.

On 31 identical prefixes with both signs available, a model producing opposite effects ±p incurs mean absolute error at least half the absolute sum of the two observed changes, by the triangle inequality. This floor averaged 7.54 mm/s and reached 11.37 in the last interval. Adaptive table averaged 11.76 on the paired subset, generic 11.28. This diagnostic includes encoder quantization. Before seeking a new prior, separate quantization from mechanical response in matched simulations and check which early changes survive blade flex. No active play, retention or physical result.

## Reproduction

With public Git object aa3cc1bef6b0 available, run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.pulse_transfer_score
.venv/bin/python -m pytest -q tests/test_pulse_transfer.py
```

Final replay used 0.87 CPU seconds excluding imports. Three completed replays used 2.80 seconds inside the scorer. Including startup, one interrupted run and two test invocations, the timed commands used 13.68 CPU seconds. Five tests passed.
