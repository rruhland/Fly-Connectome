# Does one late short-practice refresher help a long-playing arm?

TT229 qualified this test. On the same 16 frozen matches, the short-origin learner improved from 110 to 158 arm returns after opening the training cap, while the equal-dose ordinary-origin learner declined from 130 to 86. TT233 tests a narrower question within the successful short-origin learner. It asks whether briefly returning to short points late in its full-game schedule helps, compared with continuing the same learner uninterrupted. [Frozen trial definition](protocol.json)

The exact shared starting bank is TT230 local game 48, serial 596. That is after 80 genuine uncapped continuation points following the original short curriculum (32 in TT211 and 48 in TT230). The checkpoint follows from the predeclared schedule, not scores. It is the latest immutable 12-game checkpoint leaving two complete eight-game blocks. The first eight remaining games supply the matched completed-receive dose. The last eight provide the reopening assignments. [Fixed actual comparison dose](control.json)

The treatment learns normally through deliberately short simulated games, ending on a genuine own legal landing after no more than three own returns. Every prior paid joint segment remains usable under the ordinary direct controller, and new paid segments are written as usual. A legal delivered ball that ends in a native miss counts as an attempted receive. No-cap missed offers or points with no incoming ball are hidden. No intentional cutoff interrupts an incoming ball or incurs a fabricated loss, and no capped drill contributes to a long-rally record.

The first eight treatment starts and random goal streams are exactly those of the corresponding eight ordinary control games. Extra starts are needed to match the number of completed receives and come from fixed shuffled revisits of those same eight measured opening recordings, with new unrestricted continuous opponent draws. Nothing identifies a future landing to the live arm.

After matching that real dose, treatment switches back to replay-compatible complete points with open ordinary learning and the normal 240 alternation ceiling. Both histories receive the same last eight scheduled TT230 release and opponent streams. Actual subsequent exposure can differ when the learner changes the outgoing stroke. After reopening, both retained banks take the same full 16 TT230 held matches with reward updates off. Those measured openings and exact draws are pre-existing and were not practiced. They informed earlier studies, so this is a fixed reused benchmark rather than independent new replication. Report gains and losses, not just best games. There is no second refresher on failure.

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
