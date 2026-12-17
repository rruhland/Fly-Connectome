# CL395 · Accumulate evidence for which input affects each joint

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/axis_evidence.py) · [Results](results.json.gz)

Use CL394's same six active commands. Keep probabilities over 21 possible causes for each joint, including no change and four signed effect sizes from each source. Each observed movement multiplies those probabilities by the likelihood of the actual rounded joint readings under each retrospective prediction, then mixes in 2% of the original prior. The posterior mean revises subsequent commands. This deliberately sparse assumption suits these two synthetic rotations.

| Evidence | Ordinary | Positive | Negative |
|---|---:|---:|---:|
| None | 29/28 | 4/1 | 10/9 |
| Current only | 29/27 | 8/6 | 17/14 |
| Earlier only | 28/27 | 17/15 | 23/19 |
| Current and most recent | 31/28 | 13/8 | 19/16 |
| All | 28/27 | 19/17 | 26/23 |
| Omit last prior | 28/27 | 17/16 | 26/20 |
| Past wins plus current | 28/26 | 14/12 | 25/21 |
| Past faults plus current | 29/26 | 17/16 | 22/18 |
| Simple body plus memory | 22/20 | 13/7 | 22/19 |
| Reverse the correction | 29/28 | 1/1 | 3/1 |
| Supplied after six | 29/28 | 23/21 | 29/27 |

Legal / stable at both ±1 mm, each out of 40. **Passed this controlled test.** The full learner gained 20 changed returns relative to current evidence alone and 17 over CL394 carry. It displaced one ordinary win. Both masks underperformed all evidence in aggregate. These masks follow each role's own outcomes and change the amount of experience. The memory learns from motion on every attempt, independently of reward. Same development cases, synthetic interface, previously trained table controller. Check the effect of switches during actual play in [CL396](../cl396_live_axis/README.md).

Run `python -m scripts.continual.native_batch axis_evidence_trials 0 1 2`, then `python -m scripts.continual.axis_evidence_score`. Posterior replay and exact reissue use the original CL324 prefixes, verified against all native executions. 2,343 branches, 80.10 CPU seconds, 45.31 s elapsed. Constructing the correction and remaining commands took 2.38 ms median, 7.51 ms p99 and 8.09 ms maximum.
