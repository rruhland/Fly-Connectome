# CL069 · A shared action response improved learning from table awards

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/relative_action.py) · [Schedules and scores](results.json) · [Tests](../../tests/test_relative_action.py)

**Advance to [first drops](../cl070_first_roll/README.md).** The player groups wrist images without twist labels. For each group, one of three wrist actions could be best. A step away from a good response may reduce success across many situations. The model estimates how much from past wins and mistakes, sharing a reward curve across visual groups. All 27 assignments of preferences to groups remain possible, including assigning the same action to all three. Beta priors weakly favor success near a preferred action and mistakes at the opposite extreme. At decision time the player averages reward over the possible assignments and chooses the best expected action.

## Practice efficiency

Mean stable legal returns across 24 randomized practice schedules. Each entry shows later / rapid. Each schedule trains on one issued action per earlier input for each twist. The passive archive of 261 [paired views](../cl068_paired_grip/README.md) is available from the start. Only the number of awarded or failed practice movements changes. The same historical shots recur across schedules, so these measure assignment sensitivity.

| Estimates | 12 actions per twist | 30 | 87 |
|---|---:|---:|---:|
| Shared | 65.75 / 27.46 | 78.08 / 30.25 | 80.79 / 30.88 |
| Independent by group | 65.50 / 27.29 | 74.96 / 29.50 | 74.29 / 29.92 |
| Local 30 neighbors | 62.08 / 25.54 | 72.17 / 28.75 | 71.38 / 29.25 |
| Wins only | 62.67 / 26.21 | 67.21 / 27.25 | 72.12 / 28.71 |
| Mistakes only | 63.04 / 26.75 | 66.71 / 27.62 | 60.92 / 26.21 |
| Unchanged | 60 / 26 | 60 / 26 | 60 / 26 |

At 30, shared beat independent on nine schedules and lost on three per panel. At 87 it won ten and lost none. Both kinds of feedback helped relative to deleting one kind. The deletion controls also see fewer records. The advantage at 12 was small and the rapid panel remained difficult.

## Original schedule

With all 87 actions per twist the shared and independent rules tied. On 55 later inputs crossed with three twists the shared rule earned 92 legal and 82 stable, adding 25 stable and displacing three vs unchanged. On 61 rapid inputs crossed with the same twists it earned 47 legal and 31 stable, adding seven and displacing two. The local rule scored 84 legal and 70 stable on later, 48 legal and 31 stable on rapid. Stable requires both 1 mm shifts to succeed in addition to the original.

The shared rule selected the matching roll at release in 15/15 CL067 and 18/18 CL068 views. Wrong-view control matched none. These views were seen in earlier diagnostics. Only public images and one chosen table reward per practice step enter learning. Three clusters and the three action magnitudes were supplied by design. There is no continuous game, changed ball history, unseen twist or real-world transfer demonstrated here. Analysis took 2.33 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.relative_action
.venv/bin/python -m pytest -q tests/test_relative_action.py
```
