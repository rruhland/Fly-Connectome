# CL232 · Four newly covered shots for practice

[Protocol](PROTOCOL.md) · [Trials](../../scripts/continual/path_correction.py) · [Scoring](../../scripts/continual/path_correction_score.py) · [Results](results.json)

Subtract 80% of [CL231](../cl231_path_response/README.md)'s predicted tracking discrepancy from the joint path offset. Cap the change at .12 rad. Keep the original retiming, starting reference and limits. Test 62 cues on the original CL225 online histories, including all missing tracking readings. Replaying the original proposals exactly reproduced their approaches, nominal awards and stability. Stability requires winning nominal and both ±1 mm height changes.

| Rule | First legal A / B | First stable A / B | Any of four stable A / B | Added / lost stable cues across four |
|---|---:|---:|---:|---:|
| Original | 23 / 11 | 17 / 5 | 24 / 15 | 0 / 0 |
| Learned | 23 / 14 | 17 / 7 | 25 / 17 | 4 / 1 |
| Further along requested shift | 24 / 13 | 16 / 6 | 24 / 15 | 1 / 1 |
| Error from unrelated practice | 22 / 12 | 18 / 5 | 24 / 15 | 1 / 1 |
| Random direction | 22 / 13 | 17 / 8 | 24 / 14 | 1 / 2 |

**Practice gate only.** Four stable additions came on different launches, one on A and three on B. Retaining the originals raises the hindsight count from 39 to 43 of 62. Two additions came on later shots. Using the first path directly saved four and lost one nominal return, tying further movement in total. First-choice later wins stayed at 15/34 with one saved and one lost. No promotion.

The controls matched proposed correction length. Mean realized command change across the 248 paths was .380 in Euclidean norm for learned vs .369, .382 and .377. The learned change preserved the total of 184 contacts and improved legal outcomes from 116 to 125. At paired available scheduled readings it reduced mean center error from 26.23 to 25.26 and 37.08 to 35.60 mm. The gains in actual tracking are much smaller than gains in prediction. A useful correction could also alter orientation or speed.

Run python -m scripts.continual.path_correction then python -m scripts.continual.path_correction_score with the CL161 environment. 2,430 native branches and 93 worker CPU seconds. See [replication plan](../cl233_correction_transfer/PROTOCOL.md).
