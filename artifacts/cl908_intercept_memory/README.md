# CL908 · Direct movement memory retained the teacher's gain

[Protocol](PROTOCOL.md) · [Practice](../../scripts/continual/intercept_practice.py) · [Player](../../scripts/continual/intercept_memory.py) · [Trials](../../scripts/continual/intercept_memory_trials.py) · [Verification](../../scripts/continual/intercept_memory_score.py) · [Results](results.json) · [Tests](../../tests/test_free_intercept.py)

**The direct player returned 80 of 93 matched shots.** It recovered 16 nominal faults and displaced five wins. Seven recoveries survived every height, including one previous complete miss. Four complete misses remained. With fewer command changes and a net gain across five heights, it passed the gate for fresh games. The gain comes from the acquired motion. No learning takes place during this evaluation.

## Training and readout

Use 277 public forecasts including failures from CL488 online, CL523 rolling and CL905 practiced online, disjoint from CL510 by launch ID. Retain the forecast and starting references, omitting the outcomes and setup labels. Add seven nearby synthetic forecasts per example. Generate 2,216 [CL907](../cl907_free_intercept/README.md) teacher movements. At prediction time use 32 nearby forecasts with the CL404 local affine readout on six forecast coordinates. Read the integrated joint travel to impact, final joint rates and time offset. Decode with a common smooth rate profile, respecting reference and command bounds. This is an explicitly designed trajectory representation. Timing and all five joint movements come from the examples. The player uses no solver or search over simulated futures.

The aligned control regresses all rates after adjusting duration. Sparse removes the seven synthetic variants. Broken rotates movement coordinates half a bank away from the keys. None receive requested landing side. All use the initial camera forecast with the existing assisted cue and posture.

| Readout | Contacts | Legal | Five heights | Saved / lost | Command variation | Turns |
|---|---:|---:|---:|---:|---:|---:|
| CL486 rolling | 88 | 69 | 62 | 0 / 0 | 3.53 | 464 |
| CL907 teacher | 89 | 79 | 70 | 15 / 5 | 2.96 | 129 |
| Integrated | 89 | 80 | 69 | 16 / 5 | 2.84 | 123 |
| Aligned rates | 89 | 79 | 69 | 15 / 5 | 2.85 | 142 |
| Sparse | 89 | 76 | 69 | 12 / 5 | 2.84 | 125 |
| Broken | 13 | 3 | 0 | 0 / 66 | 2.32 | 135 |

The aligned and sparse alternatives tie the primary five-height total. The evidence favors the new practice source. It does not establish that the particular encoding is necessary. Same intervention definitions and movement caveats as CL907. All 372 proposed command hashes reissued. Direct retrieval median .34 ms and p99 .98 ms over 93 queries, excluding perception and actuation. Recorded CPU 131.07 seconds for the retained runs including training. An initial trial used a module name already in the archive. The old module was restored unchanged and all trials were repeated under the distinct name below.

Use the CL907 environment in a disposable checkout.

```sh
python -m scripts.continual.native_batch intercept_practice 0 1 2 3
python -m scripts.continual.native_batch intercept_memory_trials 0 1 2 3
python -m scripts.continual.intercept_memory_score
```
