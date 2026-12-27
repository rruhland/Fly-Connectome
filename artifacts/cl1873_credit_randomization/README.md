# CL1873 · What changed when the learner remembered a drop?

**Keep the existing players.** On 48 earlier offers, updating Ready earned 84 powered lifts. Freezing exactly that learner earned the same 84 on the same drops. On 24 new offers, updating beat frozen 41 to 39. The entire gain came on one drop, and giving every measured attempt a fixed reward of two preserved it. Ordinary landing earned 43. There is no reliable benefit from learning which action worked across attempts here.

![Differences in powered lifts on the paired releases](decisions.png)

## What could change

The [protocol](PROTOCOL.md) uses the paired, responsive movements verified in [CL1869](../cl1869_cycle_entry/PROTOCOL.md) and the saved public observations of [CL1870](../cl1870_flight_value/PROTOCOL.md). A [separately locked replication](VALIDATION.md) uses [CL1872](../cl1872_entry_repeat/PROTOCOL.md). Its outcomes were unseen by this analyst at that lock. All are development simulations. Each episode starts with the same preparation for both alternatives. At the first eligible revision, continue the landing feedback or join cyclic feedback. Without entry both keep landing. The choices below use actual simulated consequences of those commands. A power requires the next consecutive rise to reach 45 mm and upward face speed above 50 mm/s under the source scoring rule.

Of the 48 CL1813 practice offers, 22 reached entry and supplied 44 paired optical observations. Joining changed 22 command histories and gained four powers on two drops while losing seven on six. Keep this same practice for both tests. Each four-offer A,A,B,A history starts independently. The learner sees one selected optical count after each eligible measured drop. “Ready” uses only six public preparation features for value estimation. “Full” includes the six encoder and four flight features. Both still require the live optical entry test. Frozen retains practice and the ordinary within-drop adaptation. Cold removes practice from the chooser alone. The underlying motors already learned bouncing.

| Choice | Varied 24 | Changing 24 | Earlier total | New 24 |
|---|---:|---:|---:|---:|
| Landing | 34 | 39 | 73 | 43 |
| Join at every entry | 36 | 52 | 88 | 41 |
| Ready updating | 35 | 49 | 84 | 41 |
| Ready frozen | 35 | 49 | 84 | 39 |
| Ready wrong online action | 34 | 46 | 80 | 39 |
| Ready cold | 34 | 39 | 73 | 43 |
| Ready reversed practice | 34 | 42 | 76 | 45 |
| Ready constant two¹ | 35 | 45 | 80 | 41 |
| Full updating | 34 | 40 | 74 | 45 |
| Full frozen | 34 | 40 | 74 | 46 |
| Full wrong online action | 33 | 40 | 73 | 45 |
| Full cold | 34 | 39 | 73 | 43 |
| Full reversed practice | 36 | 46 | 82 | 41 |
| Full constant two¹ | 34 | 40 | 74 | 44 |
| Collapse all contexts | 34 | 39 | 73 | 43 |
| Better physical outcome per offer² | 37 | 53 | 90 | 47 |

¹ [Exploratory after seeing the replication](NEUTRAL.md). Replace measured online counts with the GP prior mean. Keep missingness, update the chosen action and recompute later movements.

² A diagnostic ceiling from both outcomes, with ties assigned to landing. No such access for learning.

## What determined the scores

- **Earlier offers.** Joining changed commands on 25 of 48. Only 12 had unequal powered outcomes, ten favoring join (+17), two favoring landing (−2 for join). Eight of the 12 had no earlier eligible lesson in the history. Of 17 possible gains from joining, 13 came before any lesson was available. Compared with its frozen version, Ready changed only 182015 and 182016 after seeing one on 182013. Both movements earned two on each. Full changed only 182008, where both earned zero. Ready's slot totals were 26, 19, 21, 18 and Full's were 19, 18, 21, 16. Each matched its frozen version at every slot.
- **New offers.** Joining changed commands on 14 of 24. Two offers favored join (+4) and five favored landing (−6 for join). Both gains came in the same history. Ready changed 187202 without a power difference. On 187212 its predicted join advantage fell from .086 frozen to .010, crossing the .05 threshold. Landing earned four vs two. The two prior measurements, both joins on 187209 and 187210, were two each. Both alternatives had earned two on each earlier drop. Removing either lesson at the decision while retaining the other left the advantage below .05. With every measured online reward fixed to two, only 187218 changed relative to actual Ready, a zero either way. Ready slot totals were 12, 8, 7, 14 vs frozen 12, 8, 7, 12. Omitting the best history leaves zero benefit.
- **A changed context.** On 187207 Full switched to join and lost one. The five seen on 187205 moved the contrast across the decision threshold even on B. Removing that observation at the decision with 187206 retained changed +.080 to −.008. This is a conditional omission, holding the later recorded observation fixed. Full scored 15, 7, 7, 16 vs frozen 15, 7, 8, 16. Its advantage over landing vanishes without the second history. Camera grades can mislead too. On 187217 the joined movement looked like five but physically earned two vs landing's three.
- **Transfer.** The median maximum Gaussian similarity to practice was .381 Ready vs .135 Full on earlier eligible offers and .448 vs .134 on new ones. Extra dimensions reduce overlap at the fixed scales. This alone cannot explain which action wins. On the new offers Full outscored Ready, reversing their earlier ordering. An [exploratory practice audit](EXPLORATORY.md) on the earlier offers found that removing either the second or seventh original history reduced both Ready variants from 84 to 74. Reversing training action names independently per practice history tied or exceeded 84 in 32/256 assignments. Practice associations mattered here, with fragile transfer.

## Exact reference policies

Enumerate all eight action-credit assignments for the first three attempts in each history. Every branch uses only its own selected optical feedback. Convolve independent history scores with duplicate outcomes retained. Separately place the observed number of joins uniformly among eligible releases within each panel and slot. This second comparison conditions on final counts and is only a diagnostic. Fractions include ties and describe reference policies on these fixed offers. They do not estimate population significance.

| Learner | Powers | Random credit mean | Fraction at least as high | Random placement mean | Fraction at least as high |
|---|---:|---:|---:|---:|---:|
| Ready earlier | 84 | 82.00 | .250 | 84.58 | .771 |
| Full earlier | 74 | 74.25 | .625 | 73.25 | .375 |
| Ready new | 41 | 40.25 | .563 | 42.25 | .875 |
| Full new | 45 | 45.00 | 1.000 | 42.50 | .219 |

All 262,144 credit assignments on the new Full panel earned 45, potentially through different movements. Neither test cleared the locked .05 screens. A wrong-action control alone would overstate the case for Ready. On the earlier offers, damaging the prior cost four while freezing it cost nothing.

## Play and motion

All choices opened 40/48 and 20/24 with no displaced openings and medians of one and two. No run reached eight. Both timing floors below are sums of per-offer minima over 13 shifts. Rapid turns count issued and measured movement on common windows, 41 earlier and 23 new. Speed in degrees/s and jerk per speed use duration-weighted measured arm records. Travel is mean measured degrees over 15 post-expiry intervals where both alternatives have complete tails, 25 earlier and 15 new. CL1870 used a third player for its tail mask.

| Offers and player | Reach 2 / 3 / 4 | Floors 45 / 50 mm | Turns issued / measured | Speed | Jerk / speed | Travel |
|---|---:|---:|---:|---:|---:|---:|
| Earlier landing | 22 / 11 / 0 | 70 / 70 | 34 / 28 | 19.38 | 489 | .294 |
| Earlier join | 23 / 13 / 7 | 76 / 76 | 37 / 32 | 19.78 | 531 | .567 |
| Earlier Ready | 23 / 12 / 5 | 78 / 78 | 34 / 29 | 19.94 | 509 | .461 |
| Earlier Ready frozen | 23 / 12 / 5 | 78 / 78 | 30 / 27 | 19.94 | 505 | .376 |
| New landing | 15 / 7 / 1 | 43 / 43 | 20 / 31 | 20.49 | 472 | 1.332 |
| New join | 13 / 4 / 2 | 39 / 39 | 24 / 30 | 21.02 | 511 | 1.422 |
| New Ready | 14 / 6 / 1 | 39 / 39 | 23 / 30 | 21.02 | 491 | 1.401 |
| New Ready frozen | 14 / 5 / 0 | 37 / 37 | 22 / 28 | 21.06 | 492 | 1.449 |
| New Full | 14 / 6 / 3 | 45 / 45 | 22 / 33 | 20.44 | 490 | 1.250 |
| New Full frozen | 15 / 6 / 3 | 46 / 46 | 22 / 34 | 20.44 | 490 | 1.332 |

These are short histories from related generators. No new physics was run here. This study cannot demonstrate table-only acquisition, physical safety or retention across skills. A stronger next test would use repeated eligible changes in action advantage within the same body and require chosen feedback to beat frozen and constant feedback on later movements.

## Reproduce

Run from repository root. The analysis checks the saved CL1870 choices, CL1872 film hashes, common prefixes, first command differences and equal entry features. It consumes the source physical grades. The [result](results.json.gz) includes input pins, decision details and exact distributions. CPU for the recorded analysis was 5.76 s, excluding source work, plotting and tests. Runtime is recorded, so regeneration changes the compressed hash.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
sha256sum -c artifacts/cl1873_credit_randomization/files.sha256
taskset -c 1 .venv/bin/python -m pytest -q tests/test_credit_randomization.py
taskset -c 1 .venv/bin/python -m scripts.continual.credit_randomization
taskset -c 1 .venv/bin/python -m scripts.continual.credit_randomization_plot
```
