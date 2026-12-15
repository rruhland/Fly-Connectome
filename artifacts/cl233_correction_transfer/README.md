# CL233 · The new coverage did not replicate

[Protocol](PROTOCOL.md) · [Trials and learner](../../scripts/continual/correction_transfer.py) · [Reconstruction](../../scripts/continual/correction_transfer_score.py) · [Tests](../../tests/test_path_response.py) · [Results](results.json)

Take all 52 [CL223](../cl223_arrival_clock/README.md) cues, with 23 in A and 29 in B, and reproduce the four original paths under the frozen public clock. The 27 launches share none with [CL231](../cl231_path_response/README.md) practice or [CL232](../cl232_path_correction/README.md) evaluation. These historical simulated states are known development inputs. Different actions change physical outcomes inside each stroke. Every rule sees the original history again at the next cue.

| Fixed rule | Legal first A / B | Stable first A / B | Stable with hindsight over four A / B | Legal across all 208 proposals |
|---|---:|---:|---:|---:|
| Original | 12 / 15 | 10 / 12 | 17 / 22 | 115 |
| Learned | 13 / 16 | 11 / 14 | 17 / 22 | 114 |
| Further | 10 / 16 | 8 / 12 | 17 / 21 | 118 |
| Unrelated | 13 / 17 | 11 / 13 | 17 / 21 | 118 |
| Random | 12 / 16 | 9 / 13 | 16 / 21 | 119 |

The first-choice rule gained a win per panel and displaced none, passing that local criterion. The unrelated control gained four and lost one. Across the four proposals, **no new stable cue** emerged with any correction, compared to four for learned compensation in CL232. The learned rule also added no nominal coverage here. The CL232 first-choice criterion failed and the CL233 practice criterion failed. Neither result replicated.

## Continued writing

After each attempted first path, read the arm's own encoder position at the scheduled time if available. Use the requested shift including compensation for that stroke. Fit the difference between measured and intended positions by updating the same five regularized linear estimates, each with 395 usable practice examples at entry except for cold. Freeze the rest of the agent. Cold still has the trajectory bank, prior camera and original action proposal. A and B begin separately. Within a panel the online estimates persist over launch boundaries. The scorer rebuilds every command and write from the recorded per-rule encoder streams and nominal labels. No stability checks enter memory.

| Compensation rule | Writes A / B | Changed actions vs frozen A / B | First five legal A / B | Legal A / B | Stable A / B |
|---|---:|---:|---:|---:|---:|
| Frozen | 0 / 0 | 0 / 0 | 3 / 4 | 13 / 16 | 11 / 14 |
| Online | 22 / 29 | 22 / 28 | 3 / 4 | 13 / 16 | 11 / 14 |
| Reset to prior per launch | 22 / 29 | 9 / 16 | 3 / 4 | 13 / 16 | 11 / 14 |
| Wins only | 13 / 16 | 22 / 28 | 3 / 4 | 13 / 16 | 11 / 14 |
| Faults only | 9 / 13 | 21 / 24 | 3 / 4 | 13 / 16 | 11 / 14 |
| Cold online | 22 / 29 | 23 / 29 | 3 / 4 | 12 / 15 | 9 / 12 |

Every prior-based version preserved the exact same nominal and stable labels as frozen. The median magnitude of the online change in the requested five-joint offset was just .00063 and .00049 rad. Cold saved one nominal outcome and displaced three relative to frozen. The current fit gives later measurements little influence on these familiar dynamics. Evidence for prediction does not establish useful continual behavior.

Close this direct correction. Preserve the incumbent. Run python -m scripts.continual.correction_transfer for missing shards and python -m scripts.continual.correction_transfer_score for verification in the CL161 environment. 2,754 native branches, about 62 worker CPU seconds.
