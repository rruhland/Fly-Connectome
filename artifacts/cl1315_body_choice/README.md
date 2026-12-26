# CL1315 · Recognize earlier arm behavior from joint feedback

[Offline ZIP](body-choice.zip) · [Quick start](START.md) · [Protocol](PROTOCOL.md) · [Model](../../scripts/continual/body_choice.py) · [Evaluation](../../scripts/continual/body_choice_score.py) · [Data](results.json)

**Protecting different motion profiles reduced next-reading error after switching back to a familiar setup.** Against one continually updated model, error fell 2.6% on return to physical recordings and 10.0% on return to simulation. The test supplies session boundaries. The model sees no setup identity.

The [single profile](../cl1314_servo_profile/README.md) sometimes transfers poorly. Keep earlier profiles intact. Start a session with equal weights on working copies and a fresh table-trained candidate. Each updates independently. Score the preceding forecast against the new shoulder, elbow and wrist readings. Clip each error at five counts and average across joints, discount previous losses by .97 and weight by normalized exponentials of negative loss. Reset transient motion history between activations. Preserve learned parameters and weights. Saving writes the local candidate trained from table experience, so later sessions can reuse it separately.

### Is previous Desk 65 experience useful here?

After learning Desk 65 attempts 41–50, test the continuation or one of four simulated CL1310 rooms. Errors are degrees of mean absolute next-interval change. First covers the entire first active attempt. Each candidate keeps learning.

| History | Adaptive first / all | Always use Desk | Start from table | Equal mixture |
|---|---:|---:|---:|---:|
| Desk 65, 51–58 | .08005 / .06976 | .07699 / .06946 | .10356 / .07558 | .08739 / .07079 |
| Simulation | .03656 / .03054 | .05391 / .03611 | .03759 / .03095 | .04158 / .03186 |

### Can earlier expertise survive intervening practice?

Alternate Desk 65 attempts 41–50, the first four offers in a simulated room, Desk 65 attempts 51–58, then the remaining four offers in that room. Repeat for each room. One initial simulated offer was inactive. Average within each history over all active intervals and then across rooms. **The same eight later physical recordings recur across four alternative histories.** These are development measurements.

| Return | Adaptive first / all | One pooled model | Start from table | Equal mixture | Known identity |
|---|---:|---:|---:|---:|---:|
| Desk 65 | .08168 / .07008 | .08164 / .07192 | .10356 / .07558 | .09170 / .07196 | .07699 / .06946 |
| Simulation | .03013 / .02774 | .03357 / .03083 | .04274 / .03324 | .04002 / .03253 | .02845 / .02710 |

On physical return the adaptive first attempt essentially tied pooled memory. Selection retained about 82% of the first-attempt benefit of known identity compared with a fresh table model. Using the correct earlier profile by identity remains best overall on both returns. No new physical data, live commands, task transfer or evidence of more bounces. Memory and processing cost grow with the number of profiles.

Rebuild with `python -m scripts.continual.body_choice_score`. CPU 14.35 s.
