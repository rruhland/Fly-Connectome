# CL1679 · Can a learned opening protect a new arrival?

**Keep the one-opening comparison.** The CL1678 tree appeared to preserve 44 first scores and earn 61 powered hits on its own development data. When each installation was excluded from its own training, the tree preserved 33 first scores and earned 43 hits. A single opening selected on the same training folds, with two continuations conditional on later camera evidence, preserved 44 and earned 54. The tree failed the transfer check.

[Protocol](PROTOCOL.md) · [Grouped analysis](../../scripts/continual/arrival_transfer.py) · [Results and fold membership](results.json.gz) · [Later cue](BAND.md) · [Cue analysis](../../scripts/continual/arrival_transfer_band.py) · [Cue results](band.json.gz) · [Tests](../../tests/test_arrival_transfer.py) · [Manifest](files.sha256)

## What is being compared

Use [CL1674](../cl1674_action_evidence/README.md)'s 21 × 101 choices on 22 CL1652 and 23 CL1668 active films. Three of 48 offered drops never activated and score zero throughout. There are no held-ball controls in the grid. Count consecutive powered hits from physical impact two, before expiry, with upward speed above 50 mm/s and subsequent rise at least 45 mm. For each arrival take the minimum over both actuator assignments and three timing offsets (−10, zero, +10 ms) after selecting one action shared across all six. A first score therefore requires the first powered hit to survive all six. The CL1667 reference used its original separate choices on each arm.

Refit the [CL1678](../cl1678_opening_tree/PROTOCOL.md) code in memory. Each of eight setup folds withholds one entire panel and installation combination. The two panel folds withhold all of CL1652 or all of CL1668. No repeats of an arrival cross a training boundary. The samples were used in earlier studies, including the design of the method. The two tests reuse data. These are development checks of choice on an existing physical prefix. Each action starts from CL1667's matching incoming motor estimate. No new rendering, closed-loop history, learning of subsequent body effects, movement measurement or hardware test.

The full tree sees trim, lead, speed, and the mean and spread of prior visible departure slopes within this installation. The continuation uses the current forecast revision band. An unsplit fit pools arrivals into one leaf. The protective alternative ranks openings on training data by guaranteed first scores, then hits, then utility, selecting a continuation per band. The stump keeps only the first CL1678 split. The two-opening library limits refitting to the top two protective openings from each training fold. No choices are tuned on held scores.

## Results

Each cell gives total hits, offers scoring at least once, offers reaching two and offers reaching three. No run reached four. The last rows deliberately look at held results or include those arrivals in fitting.

| Choice | Hold out installation | Hold out panel |
|---|---:|---:|
| CL1678 tree | 43 / 33 / 9 / 1 | 49 / 36 / 13 / 0 |
| Refit without earlier slopes | 45 / 37 / 7 / 1 | 51 / 36 / 15 / 0 |
| Zero earlier slopes at test | 46 / 35 / 10 / 1 | 54 / 42 / 12 / 0 |
| Pooled leaf | **54 / 44 / 9 / 1** | **54 / 43 / 10 / 1** |
| Protective leaf | 53 / 43 / 9 / 1 | 53 / 43 / 10 / 0 |
| One split | 49 / 39 / 9 / 1 | 50 / 37 / 13 / 0 |
| Two-opening library | 49 / 41 / 8 / 0 | 48 / 41 / 7 / 0 |
| Original CL1667 | 46 / 39 / 7 / 0 | 46 / 39 / 7 / 0 |
| Published tree fitted on all arrivals | 61 / 44 / 13 / 4 | 61 / 44 / 13 / 4 |
| Tree opening, perfect later choice | 54 / 37 / 14 / 3 | 57 / 38 / 16 / 3 |
| Perfect combined choice within two training openings | 61 / 44 / 14 / 3 | 62 / 44 / 14 / 4 |
| Perfect combined choice among all options | 79 / 44 / 24 / 11 | 79 / 44 / 24 / 11 |

Using the data twice inflated the tree's apparent hits by 18 over installation holdout and 12 over panel holdout. Even inside the two-opening library, giving the grader both choices yielded 12 or 14 extra hits over the actual public policy. The tree's ratio band is supplied only after the opening. The perfect alternatives use the held grid and cannot be issued.

**Installation holdout.** The tree gained four hits and lost 15 against pooling. All 11 lost first scores came without a compensating first gain. Removing any one setup left a deficit of 9–11 hits. On the eight first offers the tree scored nine hits across six offers vs ten across seven. The nominal arm totals without timing shifts were 56 and 48 vs 56 and 54. The pooled opening was 20 in seven folds and 4 in one. The protective leaf selected 20 in all eight. The restricted library selected both openings on two of the eight held setups. Earlier slope statistics entered five full trees, although the published full-data tree never used them.

**Panel holdout.** Training on CL1652 and testing CL1668 gave the tree 33 hits vs 32 pooled. The reverse transfer gave 16 vs 22. The tree gained five hits and lost ten combined, including eight displaced and one added first score. Removing any installation left a deficit of 2–7 hits. Both earned ten hits on the eight opening offers. Nominal arm totals were 56 and 52 vs 57 and 56. The weaker response retained 14 of 20 active first scores vs 19 pooled.

## When information arrives

The public revision threshold separated the two graded material levels on all 45 active offers. Yet seven of eight missing weak first scores in the installation test were already impossible under the chosen opening, even granting every continuation. For example, the tree selected opening 17 across setup 3 on CL1652. That gained two hits on the lively drops and lost four first scores on the weak drops. Only two of its six training leaf examples reached the lower ratio band.

In the exploratory [follow-up](BAND.md), train one pooled policy per previous observed band or per current band. For the latter, try guessing the current band from the last one, retaining the real revision for the continuation. The previous band matched on 22 of 37 opportunities. First activations without a prior used the pooled choice for those historical controls. Cells give hits and first scores.

| Opening evidence | Installation | Panel |
|---|---:|---:|
| No previous band | 54 / 44 | 54 / 43 |
| Train directly on the previous band | 52 / 43 | 52 / 39 |
| Assume persistence | 50 / 36 | 49 / 39 |
| Assume reversal | 51 / 34 | 53 / 37 |
| Give the opening this drop's future revision | 62 / 43 | 55 / 43 |

Even the unavailable cue lost one previous first score in each comparison. These films favor keeping early effort broadly compatible and learning where to change the continuation. Reopen early specialization with independent evidence available before the first write and a test that preserves weak first scores.

## Reproduce

Use an output-free copy of this directory retaining both protocols, alongside the historical studies. The two scripts open outputs exclusively. Input hashes are in each result. CPU times vary, so the manifest verifies the original files only.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.arrival_transfer
.venv/bin/python -m scripts.continual.arrival_transfer_band
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_arrival_transfer.py
```

Seven tests passed. CPU time was 3.91 s for grouped fits and 2.63 s for the exploratory study before serialization. Including startup and tests, the three commands took approximately 10.1 CPU seconds. Prior simulation cost is excluded.
