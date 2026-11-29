# When the seven-return lesson left the live motor bank

All 29 rewarded movements from the real short practice point were still in memory through 24 ordinary online games. Three were evicted by the final own reward of game 25. The remainder disappeared by the seventh own reward of game 26. By the time the lesson was gone, play in the original lesson and no-lesson branches already differed, so changes in the later score cannot be attributed to forgetting alone. [Exact lifetime and signed command ledger](lifetime.json)

| Warm course games | Actual new rows | Lesson rows at end | No-lesson own / TT37 | Lesson own / TT37 |
|---|---:|---:|---:|---:|
| 1–12 | 255 | 29 | 58 / 70 | 57 / 69 |
| 13–24 | 397 | 29 | 79 / 91 | 89 / 101 |
| 25–36 | 361 | 0 | 49 / 60 | 83 / 94 |
| 37–48 | 124 | 0 | 61 / 73 | 27 / 38 |

Every game boundary was reconstructed in chronological order from four actual earned checkpoint tails. The reconstruction reproduced all recorded before/after state digests and tagged each changed entry to its corresponding true own reward. The 29 lost sensorimotor rows were matched exactly to the practice bank. The first loss during game 25 occurred at control tick 1990 (33.177 s); final loss during game 26 was at tick 678 (11.317 s). State and trajectory checksums, tags, signed control neighborhoods, and native reward pulses are preserved. The partnered ordinary histories diverged much earlier, at ticks 75 and 70 respectively. The lesson branch led by 33 own returns across the two games where eviction began and lost those 33 in the 22 games starting after complete absence. It also earned 28 more returns within game 26 after the last lesson row was gone. That chronological contrast is motivation, not a causal comparison. [Original 48-game course](../tt158_continue_short_practice/README.md)

## An equal-capacity causal recall test

A generic admission event is an explicit practice session's first nonempty short paid point (at most eight own returns). Its real camera/encoder motor fragments stay available immediately with ordinary stock learning. Treat the bounded reserve as dormant until a complete subsequent normal game has left none of the tagged episode in the active bank. In this retrospective construction the explicit practice session had one game, with seven genuine arm returns. No release identity, scheduled tick, comparison outcome, or true simulator ball state enters retrieval. This particular lesson motivated the study, so the trial assesses conditional recall of an acquired episode, not a universal detector of salient lessons.

The test reuses the actual 26-game chronological warm exposure and copies its exact final 768-slot bank. At the first eligible boundary, the practice and older arms replace only its oldest 29 entries. The older reserve contains the same number of rows and seven distinct paid groups from one earlier ordinary episode, selected by row count, number of paid groups, and recency without any evaluation results. Each treatment retains the same 739 recent entries. Every future paid return still writes new direct joint experience. One ordinary arm keeps all 768 slots rolling and never recalls. All arms use the same retrieval, regulator, camera, controller, and continuous random reactive TT37. On recall there are 768 active slots, of which 29 (3.78%) are durable, and no new simulator practice. [Prespecified releases, assignments, and bank fingerprints](protocol.json)

The same eight measured releases and opponent streams are used for all three arms, against an unchanged, independently sampled reactive opponent. They are physically distinct and excluded from the training banks, the TT143/152/153/158 courses, and TT168's reserved future practice and assessment. Some unrelated past experiments used the same measurement corpus. These are new starts for this learned bank and an independent course, not a claim that every release ID is globally unused.

## Fixed recall made the later learner worse

Both reserve arms shortened seven of eight games versus ordinary continuation. Practice recall fell from 100 to 29 legal arm returns across the eight games, and the matched older recall reached 41. The median game fell from 11.5 to four and five respectively. Real rewards still updated all arms continuously. Fewer returns also meant fewer new fragments to learn from in the reserve arms, not merely a slower rate of writing updates. [Paired scores, overlap receipts, and first changed signed controls](results.json)

| Post-26 memory treatment | Own / TT37 legal returns | Own returns per game, median | Newly earned rows | Actual controls | CPU ms per control |
|---|---:|---:|---:|---:|---:|
| Ordinary rolling memory | 100 / 108 | 11.5 | 434 | 10,383 | 25.32 |
| Practice episode reserve | 29 / 37 | 4.0 | 129 | 3,672 | 25.09 |
| Equal older episode reserve | 41 / 49 | 5.0 | 174 | 4,732 | 24.81 |

Both reserves lost the exact same previously paid incoming ball on 7906 and rescued none. On the first independent release 2888, both interventions made the same signed change at tick 84 before any reward, with the same incoming physical prefix. They differed from each other only from tick 172, after one actual paid return. On 4385 and 7906 the two reserve arms issued identical controls throughout. Practice versus older averaged −1.5 returns per game, with a paired mean interval from −3.625 to +0.25. Together these results reject this use of fixed reservation. They do not distinguish the cost of removing the same 29 initially recent entries from the cost of keeping a smaller rolling bank thereafter. The optional original single-lesson active arm was not run because the recall comparison was negative. [Ordinary tape](ordinary.json.gz) · [Practice recall tape](practice.json.gz) · [Older recall tape](older.json.gz)

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt170_episodic_retention seal
nice -n 4 python -m scripts.experimental.tt170_episodic_retention ordinary
nice -n 4 python -m scripts.experimental.tt170_episodic_retention practice
nice -n 4 python -m scripts.experimental.tt170_episodic_retention older
python -m scripts.experimental.tt170_episodic_retention report
```
