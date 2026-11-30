# Does one late short-practice refresher help a long-playing arm?

TT229 qualified this test. On the same 16 frozen matches, the short-origin learner improved from 110 to 158 arm returns after opening the training cap, while the equal-dose ordinary-origin learner declined from 130 to 86. TT233 tests a narrower question within the successful short-origin learner. It asks whether briefly returning to short points late in its full-game schedule helps, compared with continuing the same learner uninterrupted. [Frozen trial definition](protocol.json)

The exact shared starting bank is TT230 local game 48, serial 596. That is after 80 genuine uncapped continuation points following the original short curriculum (32 in TT211 and 48 in TT230). The checkpoint follows from the predeclared schedule, not scores. It is the latest immutable 12-game checkpoint leaving two complete eight-game blocks. The first eight remaining games supply the matched completed-receive dose. The last eight provide the reopening assignments. [Fixed actual comparison dose](control.json)

The treatment learns normally through deliberately short simulated games, ending on a genuine own legal landing after no more than three own returns. Previously paid joint segments remain usable under the ordinary direct controller until its normal FIFO displaces them, and new paid segments are written as usual. A legal delivered ball that ends in a native miss counts as an attempted receive. Every native miss and every point with no legal incoming ball remains in the ledger. No intentional cutoff interrupts an incoming ball or incurs a fabricated loss, and no capped drill contributes to a long-rally record.

The first eight treatment starts and random goal streams are exactly those of the corresponding eight ordinary control games. Extra starts are needed to match the number of completed receives and come from fixed shuffled revisits of those same eight measured opening recordings, with new unrestricted continuous opponent draws. Nothing identifies a future landing to the live arm.

After matching that real dose, treatment switches back to replay-compatible complete points with open ordinary learning and the normal 240 alternation ceiling. Both histories receive the same last eight scheduled TT230 release and opponent streams. Actual subsequent exposure can differ when the learner changes the outgoing stroke. After reopening, both retained banks take the same full 16 TT230 held matches with reward updates off. Those measured openings and exact draws are pre-existing and were not practiced. They informed earlier studies, so this is a fixed reused benchmark rather than independent new replication. Report gains and losses, not just best games. There is no second refresher on failure.

## The refresher worsened reopening and did not improve the retained bank

Both histories learned from **45 actual completed receives** immediately after the same mature checkpoint. The refresher earned three more returns and 15 more fragments, but spent nine additional launches and 15.52 more actor CPU seconds on that matched dose. Its first capped point matched every ordinary control and native event through the early finish. Twelve drill stops were on actual own landings, with the final cap shortened to two. The ordinary games instead delivered 26 attempted receives after the arm had already made three returns. [Capped tape and exact acquired bank](cap-boundary.json.gz)

| Equal refresher dose | Real starts | Paid / missed | Credited rows | Actor CPU seconds |
|---|---:|---:|---:|---:|
| Uninterrupted | 8 | 37 / 8 | 170 | 100.34 |
| Capped refresher | 17 | 40 / 5 | 185 | 115.86 |

| Full-point comparison | Arm / TT37 legal returns | Median | Zero | At least five | At least 15 | Best |
|---|---:|---:|---:|---:|---:|---:|
| Uninterrupted, live reopening roster | 73 / 81 | 9 | 0 | 6 | 2 | 17 |
| Refreshed, same live reopening roster | 34 / 42 | 5 | 0 | 5 | 0 | 6 |
| Uninterrupted, frozen held roster | 88 / 104 | 3 | 1 | 6 | 1 | 22 |
| Refreshed, same frozen held roster | 77 / 93 | 3.5 | 1 | 6 | 1 | 16 |

On the eight reopened games, six shortened, one lengthened and one tied. The total loss was 39 returns, including 36 after five to 14 prior own returns. The paired mean interval was −8.50 to −1.25 per game. Each learner missed eight actual offers, but the refresher played through only 42 legal deliveries versus 81 for uninterrupted. All 14 exactly matched incoming offers paid in both histories. [Full reopening tape](reopened.json.gz)

On the frozen 16, five lengthened, six shortened and five tied. The total loss was 11 returns, with a paired mean interval from −3.19 to +1.81. The largest gains and losses were 4385 (1→12) and 6411 (14→2), with all other launches retained. Twenty exact shared balls paid in both and two missed in both. The frozen refreshed actor returned two of nine projected low-wing balls, versus eight of 11 for uninterrupted. Neither returned a low-center ball (0/8 each). The final 768-row refreshed bank includes 425 rows from before the fork, all 185 capped-acquired rows, and 158 new rows from reopening. The retained screen did not pass, and there were no matched incoming rescues or qualifying new long points that called for an additional native witness. No retest or new variant followed. [Frozen refreshed tape](assessment.json.gz) · [All paired scores, matched offers, geometry and lineages](results.json)

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt233_spaced_refresher seal
python -m scripts.experimental.tt233_spaced_refresher attach
nice -n 4 python -m scripts.experimental.tt233_spaced_refresher capped
nice -n 4 python -m scripts.experimental.tt233_spaced_refresher reopen
nice -n 4 python -m scripts.experimental.tt233_spaced_refresher exam
python -m scripts.experimental.tt233_spaced_refresher report
nice -n 4 python -m scripts.experimental.tt233_spaced_refresher verify
```
