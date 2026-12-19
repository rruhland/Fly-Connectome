# CL614 · Can the learner identify which motor memories to suppress?

[Protocol](PROTOCOL.md) · [Movement](../../scripts/continual/recall_credit.py) · [Analysis](../../scripts/continual/recall_credit_score.py) · [Results](results.json) · [Tests](../../tests/test_recall_credit.py)

The leave-one-out comparator in [Ghorbani and Zou's Data Shapley implementation](https://github.com/amiratag/DataShapley/blob/master/DShap.py) measures the change in value after deleting an example and retraining. Here we can delete a memory during recall, repeat the same physical opportunity in native simulation and observe the change in legal credit. The repeated opportunities are a training intervention. The procedure does not estimate Shapley values.

For each of the 93 CL510 decisions, rank the nearest 32 demonstrations by how much deleting each changes cumulative commands through the forecast arrival. Replay omission of the eight largest influences one at a time with CL486's later optical revision intact. Leave the whole launch out of the estimate of whether losing that memory helps. Give each other launch a total weight of one, split equally over its opportunities. Divide each memory's weighted net gain by one plus its weighted exposure. Drop the best positive one or leave the bank intact.

| Readout | Omitted | Legal | Stable | Saved | Lost |
|---|---:|---:|---:|---:|---:|
| Unchanged | 0 | 69 | 64 | 0 | 0 |
| Largest change | 93 | 69 | 59 | 3 | 3 |
| Learned | 77 | 68 | 63 | 0 | 1 |
| Reversed | 60 | 70 | 63 | 2 | 1 |

Stable means legal at nominal height and at both ±1 mm shifts. Among 744 changes, 12 rescued an original loss and 12 displaced a win. The rescues covered only four of 24 failures, two stably. Six distinct prior wins were at risk. The 90th percentile among 1,000 within-shot permutations was 69 legal. Retire global suppression and single omissions. This assisted, retrospective practice comparison provides no evidence for single-attempt online credit.

Under CL510 settings run `python -m scripts.continual.native_batch recall_credit 0 1 2 3` then `python -m scripts.continual.recall_credit_score`. Primary implemented and reissued the movement checks. Recorded CPU time 82.55 s.
