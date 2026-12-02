# TT287 · Ordinary full-point learning against the expanded stock opponent

The starting controller is the exact bank earned by TT275's forty short wing points. TT287 does not change the near actor, stock body, observations, physical opponent, reward, or referee. It opens ordinary online updates on TT273's whole reactive points and freezes the attained exit bank on the same independently assigned games as the entrance bank. The frozen median rose from 2.5 to 6.5 near returns on twelve new, unfiltered starts. Eight improved, two regressed and two were unchanged. Both frozen tests kept all twelve starts.

The live practice cutoff is the first completed whole point after at least 64 genuinely resolved legal incoming offers and both preassigned probes. It never cuts a ball in flight or removes a later miss to match dose exactly. Actual starts, dose overrun, errors and zeros all remain in the ledger. The two locally matched probes begin from exactly the same physically attained banks at practice points 1 and 3, but freeze the practice reward writes. Those probes measure within-point consequences of real rewards, not held transfer.

The measurement filter is the established TT278 extension of the historical launch bounds. The roster compiler excluded historical declared measurements and exact physical fingerprints, including the entire TT275 candidate pool and all of TT284's sealed cohort. It found 98 available independent recorded flights. Twelve were assigned to the held test and 32 distinct ones to a fixed practice reserve. No launch was physically screened. Neither an opening sector nor a later sector was selected for the learner. The original TT273 far mechanism still tries its own physically qualified cell portfolio and, where appropriate, the original explicit fallback. [Sealed roster, model/source hashes and launch fingerprint allocation](protocol.json)

## Actual practice

The eight actual practice starts scored `[0, 0, 25, 1, 21, 7, 0, 9]` near and `[1, 1, 26, 2, 22, 8, 1, 10]` far. There were 71 resolved legal receiving offers, 63 near legal returns and eight misses. After seven points the dose was only 61. Point 8 ended naturally after ten further offers, so the protocol overran by seven, including the last miss. None of the three zero-return points wrote to memory. The 306 new archive rows replaced 39.84% of the fixed 768-row bank. The other 462 original rows retained bytewise identical states, goals and tags. [Actual boundary](training-boundary.json) · [Training tape](live.json.gz) · [Attained bank](live.npz)

The preassigned 2864 fork scored 0 either way with identical commands and events. On 7397 the same starting archive and physical opponent scored 12 frozen and 25 live. All physical events and issued controls matched until control 711, after six real own legal landings. Both runs returned all seven exactly shared incoming balls, including the one that produced the first changed command. The subsequent reactive replies differed. This is a within-point effect of ordinary reward-enabled writes, not thirteen individually matched shot rescues. [Frozen point 1](fork-01.json.gz) · [Frozen point 3](fork-03.json.gz)

## Frozen held games

| Bank | Own / far legal returns | Median own | Zero | ≥5 | ≥15 | ≥30 | ≥100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Entrance | 62 / 73 | 2.5 | 3 | 4 | 1 | 0 | 0 |
| Attained exit | 138 / 149 | 6.5 | 2 | 7 | 4 | 1 | 0 |

The point deltas in seal order were `[9, 10, 1, 3, 16, 1, -9, -7, 27, 0, 0, 25]`. The mean gain was 6.33 own returns per start with a paired release-bootstrap interval of 0.33 to 12.67. Removing the largest gain (6809, +27) still leaves +49 own returns, median 2→6 and ≥5 games 3→6, though the eleven-start mean interval crosses zero (−0.82 to 10.18). The first and second six starts gained +40 and +36 respectively, but the second six include both declines. Raw own and far counts rose together because these were longer rallies, not because losses were hidden. Each bank missed 11 of the actual legal receives it encountered. On 12804 neither bank received a legal far return and both scored zero. One eligible far feed failed to produce a legal delivery at each bank. Three further exit requests had no legal ball to the far side. [All launch pairs, failure accounting, proposal attempts and release-level sensitivity](results.json) · [Frozen entrance tape](before.json.gz) · [Frozen exit tape](after.json.gz)

New exact-path cell deliveries rose from 32 to 73 and their paid returns from 23 to 69, with 19 and 32 different certified selected cells respectively. The other new-cell outcomes, including native touch or touch censoring before the expected witness, remain separate from exact paths. Ordinary fallback paid 38/40 at entrance and 67/74 at exit. Opening conversion rose from 9/11 to 10/11. After the third legal offer it went from 38/44 to 110/119. These later offers are consequences of the actor's earlier returns, not individually randomized matched comparisons. Fourteen incoming balls match exactly through far contact, separation and first legal near bounce. Twelve were returned by both, one was missed by both, and one low-or-wide opening (10756, `cell:-4,23,2`) was newly returned. [Exact pair and cell accounting](results.json)

Both banks touched that same incoming ball on 10756. The entrance bank touched at 1.521 s and hit out. The exit bank touched 46 ms earlier and legally landed on the far half at `(x=0.508, y=0.244) m`, giving a reactive nine-return point. Independent reissue of both command tapes matched every event, placement, score and receive trace, with zero penetration over 1,005 entrance and 7,795 exit CAD samples. That is the directly matched held rescue. [Native replay and clearance receipt](native-witness.json)

The 24 unused practice starts are preserved in order with twelve new independent measurement-and-seed cards for a separate follow-on. None was played to select the set. It takes 462 more real row insertions to turn over the original bank. Full turnover tests retention under the same widened opponent law, not whether success is already consistent or across every stock-reachable shot. [Untouched follow-on reservation](next-reserve.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt287_ordinary_cell_learning seal
python -m scripts.experimental.tt287_ordinary_cell_learning train
python -m scripts.experimental.tt287_ordinary_cell_learning before
python -m scripts.experimental.tt287_ordinary_cell_learning after
python -m scripts.experimental.tt287_ordinary_cell_learning forks
python -m scripts.experimental.tt287_ordinary_cell_learning reserve
python -m scripts.experimental.tt287_ordinary_cell_learning report
python -m scripts.experimental.tt287_ordinary_cell_learning verify
```
