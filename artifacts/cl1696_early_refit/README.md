# CL1696 · An early learned movement made three complete misses recoverable

**Keep the original player.** A first-packet movement learned from previous approaches let the arm return two previously untouched balls with its first choice of strike. Both movements worked at nominal and ±1 mm incoming height. Across 228 approaches this combination gained 11 nominal returns and lost ten previous wins. The continual memory with the ordinary ending scored one more legal return and tied the new ending on three-height wins. These are isolated historical replays. They give no complete-game streak estimate.

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/early_refit.py) · [Native replay](../../scripts/continual/early_refit_native.py) · [Scoring](../../scripts/continual/early_refit_score.py) · [Trials](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_early_refit.py) · [Hashes](files.sha256)

## What changed

[CL1609](../cl1609_split_pace/README.md) learned to start moving when the first inward ball estimate appeared. It kept the original strike target. [CL1687](../cl1687_rally_transfer/README.md) estimated approach speeds from encoders and refit the strike after an assigned pan change. Here the arm learns the early movement, keeps moving through the ordinary cue and fits time, position and strike velocity from the resulting reference and increment. This tests whether the two mechanisms work together.

- The first packet predicts a sustained approach rate by local linear regression on the nearest 32 earlier packet and movement pairs. A four-read ramp starts immediately. The ordinary cue interrupts after 1–23 reads, median 11. The elapsed lead and the later CL908 command code supply the label only after the current commands are complete. No award or native state enters that association.
- Start from 159 CL909 examples. Compare a frozen copy, a copy with labels rotated halfway, and a continual copy with one new write per approach, reaching 386 earlier examples before the final prediction. Waiting gives the historical player. Practice, CL914 and CL1102 have disjoint launch identities. Retain CL914 history for CL1102. The CL908 bank and empirical speed estimates stay fixed.
- Use the original projected transverse gap above 55 mm as a warning. This covers 71 approaches including six short revisions, all 28 complete misses and 27 nominal wins. On a warning, the offline CL1687 solver now begins at the moving reference. Blend from the last increment, keeping each practice speed cap at least as large as its incoming speed. Choose the lowest predicted cost. Other strikes use the CL1609 ending for their assigned preparation. Every command is bounded by .8.
- Grade native replies from the first inward packet with the original subsequent optical packets held fixed. Stable means the **same movement** was legal at nominal and both ±1 mm starting heights. Replay shifts only for nominal wins. Heights between these three remain unchecked, an important limitation given CL1687. Reuse CL1609's pinned grades for three unchanged preparations on the other 157 approaches. Verify the original commands everywhere and check exact prior trajectories, contacts, legal returns and stability for all three controls on warnings.

## All follow-ups

Each panel has 24 launches. Cells give nominal legal / stable. Gains and losses compare nominal legal returns with the original over both panels. The final columns count **stable** rescues from complete misses and from contacted balls that originally failed to land legally.

| Preparation and ending | CL914 / 113 | CL1102 / 115 | Total / 228 | Gains / losses | Misses / 28 | Contact faults / 20 |
|---|---:|---:|---:|---:|---:|---:|
| Wait, ordinary | 89 / 84 | 91 / 82 | 180 / 166 | 0 / 0 | 0 | 0 |
| Wait, refit | 84 / 77 | 89 / 78 | 173 / 155 | 3 / 10 | 0 | 0 |
| Frozen, ordinary | 92 / 85 | 91 / 83 | 183 / 168 | 3 / 0 | 0 | 2 |
| Frozen, refit | 90 / 81 | 90 / 85 | 180 / 166 | 10 / 10 | 1 | 5 |
| Rotated, ordinary | 91 / 86 | 87 / 79 | 178 / 165 | 2 / 4 | 0 | 1 |
| Rotated, refit | 88 / 81 | 84 / 77 | 172 / 158 | 6 / 14 | 0 | 1 |
| Continual, ordinary | 92 / 86 | 90 / 82 | 182 / 168 | 3 / 1 | 0 | 2 |
| Continual, refit | 89 / 83 | 92 / 85 | 181 / 168 | 11 / 10 | 2 | 5 |

For continual preparation, refitting gained nine and lost ten nominal returns relative to keeping the ordinary ending. It gained seven stable returns and lost seven. Against the original it raised contacts from 200 to 212, gaining 13 complete misses and losing one contact. Only two of those 13 new contacts became legal. The protocol required improved stability over both waiting and frozen refits on each panel without losing nominal wins. The continual refit lost a nominal win to frozen on CL914 and tied its stable count on CL1102. Stop here.

Continuing to write reduced mean Euclidean approach prediction error from 10.28 to 9.87 mrad per read across all 228, compared with 33.60 for rotated labels and 39.78 for waiting. On the 15 CL1102 complete misses it **increased** from 11.72 to 12.03. The label predicts how the old motor would move. That motor originally missed all 15.

## Where the earlier movement mattered

![Every complete miss, ordered by lead, and each fitted strike](misses.svg)

[Figure source](../../scripts/continual/early_refit_plot.py) · Rank one is the actual choice. Other columns are retrospective opportunities across lateral targets. All 28 ordinary misses remained misses with every ordinary ending. Of the 28, 14 still saw no contact with any fitted strike. Eleven saw contact without a legal return. Only three became legal, all on CL1102 with correctly paired memory.

- **11580, leg 5.** Five reads of lead sufficed. At the cue the measured pan had shifted −.105 rad and roll +.119 rad with continual memory. The best fitted gap fell from 79 mm while waiting to 34 mm. Every frozen and continual finalist won at all three heights. Waiting and rotated labels missed with all three finalists.
- **4708, leg 5.** With 21 reads of lead, the measured pan shifted +.273 rad when frozen and +.312 rad with continual updates. The second choice was stable in both. Only continual memory made the first choice stable. Waiting and rotated labels produced no contact.
- **10669, leg 1.** With 16 reads of lead, frozen memory led to a stable second choice. Updating changed the measured pan shift from +.206 to +.150 rad. The second choice still won at nominal and +1 mm and lost at −1 mm. Both first choices failed.

In hindsight the frozen memory offered three stable miss rescues and continual memory two. The examples suggest retaining several previously successful early movements in similar public situations and learning which ending to preserve. A smaller average error in predicting the old approach alone gives little guidance on that decision. An evaluation would need to charge every displaced ordinary win and retest the entire game with new observations.

## Motion on the 71 warnings

Mean variation sums absolute changes across five joints from the first inward read to the shortest common nominal history within each warning. A rapid turn follows a previous direction reversal on that joint within three reads, counting reversals between increments both above .001 in magnitude. The measured speeds differ. All five rows had zero rapid command turns.

| Movement | Command variation | Velocity variation, rad/s | Rapid measured turns | RMS speed, rad/s | RMS jerk / speed, s⁻² |
|---|---:|---:|---:|---:|---:|
| Wait, ordinary | 3.46 | 24.10 | .82 | 1.23 | 600 |
| Wait, refit | 3.46 | 22.63 | .96 | 1.27 | 505 |
| Frozen, refit | 3.38 | 21.46 | .87 | 1.24 | 432 |
| Continual, ordinary | 3.16 | 19.55 | .37 | 1.10 | 421 |
| Continual, refit | 3.43 | 21.87 | .94 | 1.25 | 436 |

## Reproduction

The native run issued 2,357 new evaluations, including shifts and controls. It took 174.1 CPU seconds including startup and serialization, scoring 7.8 seconds and plotting 6.2 seconds. The median four-preparation command batch on warnings took .882 CPU seconds. This solver is an offline experiment. All public observations after a changed action were fixed to the archived game. Earlier examples also came from that archived history. No live controller or backpropagation was used in this experiment.

Use a clean output directory retaining PROTOCOL.md. The producers create new files exclusively. The tests and hash check can run directly on this archive.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
(ulimit -t 287 && taskset -c 3 .venv/bin/python -m scripts.continual.early_refit_native)
taskset -c 3 .venv/bin/python -m scripts.continual.early_refit_score
taskset -c 3 .venv/bin/python -m scripts.continual.early_refit_plot
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_early_refit.py
sha256sum -c artifacts/cl1696_early_refit/files.sha256
```
