# CL400 · Revised motion from mid-swing vision

[Protocol](PROTOCOL.md) · [Model](../../scripts/continual/active_revision.py) · [Worker](../../scripts/continual/active_revision_trials.py) · [Audit](../../scripts/continual/active_revision_score.py) · [Results](results.json)

The learner uses a new camera estimate about 16 ticks before predicted contact, computes the change relative to its original forecast, and learns its relationship to a later inbound measurement on previous movements. There is one opportunity to revise, then direct references are recomputed each tick. The model observes 81 and 70 historical offers including mistakes. They come from CL387 on two player histories with shared launches. The player remains on its own original historical trajectory after each tested action. The late observation control receives future information.

| Input for revision | Later legal / stable A of 57 | Later legal / stable B of 46 |
|---|---:|---:|
| No revision | 34 / 28 | 24 / 22 |
| Current arm alone | 37 / 29 | 24 / 21 |
| New camera projection | 35 / 27 | 24 / 18 |
| Average both forecasts | 34 / 26 | 24 / 20 |
| Learned | 34 / 26 | 25 / 21 |
| Reverse learned correction | 32 / 24 | 20 / 16 |
| One earlier sample | 36 / 28 | 24 / 19 |
| Omit last | 34 / 27 | 23 / 20 |
| Later optical teacher | 37 / 31 | 28 / 22 |

**Fail.** Learned saves / losses were 4 / 4 and 4 / 3. Openings fell from 23 to 22 and tied 22 respectively. On all offers normalized RMS forecast error fell from .899 to .847 and .565 to .470, while equal blending reached .588 and .390. This measures agreement with later observations. On the seven common CL398 second-shot faults, the union recovered 5777 and 15374 stably. No variation made contact on the four low descending shots. Do not expand this method to games.

Run `python -m scripts.continual.native_batch active_revision_trials 0 1 2 3`, then `python -m scripts.continual.active_revision_score`. 3,169 native branches, 110.34 CPU seconds and 46.02 s elapsed. Reading the learned weights and constructing up to 46 commands offline took median 6.85 ms, p99 25.03 ms with five overruns. This excludes image processing, packet extraction and writing. No inference deadline claim. All forecasts refit from strict predecessors and all commands reconstructed with exact factual prefixes.
