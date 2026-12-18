# CL509 · What does the body learn on an unsuccessful table shot?

[Plan](PROTOCOL.md) · [Learning and active drops](../../scripts/continual/body_lessons.py) · [Scoring](../../scripts/continual/body_lessons_score.py) · [Results](results.json) · [Tests](../../tests/test_scatter.py)

On the 19 [CL486](../cl486_live_revision/README.md) development games that reached two returns, pair the final successful reply with the next arm fault. Both are responses to the opponent. Give the same inverse learner 24 joint observations and actions from each chosen attempt. Each time a new encoder observation arrives, the earlier actions get labels for what movement they actually achieved. The model can learn those associations regardless of the game outcome. Each single-source fit gets 26,220 overlapping joint and horizon labels. Mixed averages the sufficient statistics above an identical prior, using twice as many distinct attempts at half weight. No game outcome enters the fit beyond assigning the histories.

All models update on the drop. All have the table contact mapping. Each starts independently, with no previous drop experience. Only the inverse movement history differs. Before this comparison we excluded both handle-first cases from [CL505](../cl505_scatter/README.md). Both stay in that report. These six releases are familiar development cases.

| Flights | High +x | −x | +y | Shifted +x | −x | +y | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Table wins | 4 | 4 | 5 | 5 | 6 | 3 | 27 |
| Table faults | 3 | 5 | 4 | 4 | 4 | 4 | 24 |
| Mixed | 5 | 5 | 4 | 4 | 5 | 4 | 27 |
| Cold | 3 | 4 | 3 | 5 | 5 | 3 | 23 |
| Larger CL448 table history | 6 | 7 | 3 | 6 | 7 | 4 | 33 |

Wins led cold by three and one in the two settings, with +2 after removing the best gain. Faults gained two and lost one, and mixed gained four then tied. None lost a three-flight milestone. Only wins passed the test for further study. All three fits first changed the CL448 requests at tick 10 on all six releases, confirmed by replay under the recorded CL448 inputs. The smaller fits each displaced some of CL448's success. Do not replace it. CL448 had 413,495 overlapping labels and a different practice history. Its advantage cannot be assigned to sample count alone.

The distinction is in the motions that occurred. The final action of a rally can have quite different timing and position from an earlier win. It would be premature to discard experience from mistakes. Repeat on fresh conditions with movement coverage controlled before making a claim about what to retain. The table player did not read this inverse during the original games. This is transfer of recorded experience. It does not demonstrate a shared continually improving controller.

CL505 settings, `python -m scripts.continual.native_batch body_lessons 0 1 2`, repeat with slots 4, 5, 6 and run `python -m scripts.continual.body_lessons_score`. Primary, 298.35 worker CPU seconds in 105.81 plus 61.92 seconds elapsed.
