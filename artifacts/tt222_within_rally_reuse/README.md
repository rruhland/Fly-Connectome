# TT222 testing learning during an actual rally

The 12 consecutive primary games and replication decision were committed in `0506e47c` before the source learner played any block-two points. The source is the ordinary live TT216 learner already trained to reuse its own rewarded and unrewarded joint motions. No draw, shot, or previous reward was selected according to these outcomes.

At each assigned point both arms get the exact latest factual motor bank, game serial and last 256 true recorded reuse labels. The active arm makes both updates normally. The frozen arm blocks only new writes to both stores during this single point. Both issue independent control with the same planning seed and actual opening and reaction draws. The next pair starts from the latest verified *factual* state, never the experimental frozen state.

The working checkpoints come from TT216's immutable 72- and 84-game snapshots. TT222 verifies the active arm against every archived factual action, event, placement, search and checkpoint digest. It carries this reproduced state between its own consecutive comparisons and checks the final post-84 checkpoint byte for byte. This does not require late fragments after 84 to still contain earlier evicted lessons. Neither source worker nor original benchmark changes. Each TT222 case is also checkpointed for restart.

TT212 runs both arms separately on their actual RGB and encoders, avoiding duplicate rendering and physical exchanges on equal issued controls and native predictions only for byte-matched inputs. If the arms differ, the first different action is executed in independent native suffixes. A difference before the first real reward is an error. The analysis preserves all zeros, counts exactly matched actual first or later arrivals, reports whether a changed scored contact received a native answer, and distinguishes common-arrival effects from overall performance under the ensuing different physical balls. Workload counts come from the actual runner, including headless replay.

Block three is reserved unless at least three primary games improve and the aggregate gain remains positive after removing the largest improvement. The replication cards use all their original independent target streams, as scheduled. One release recurs between rosters, as allowed by the original 72-release repeat design.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt222_within_rally_reuse primary
python -m scripts.experimental.tt222_within_rally_reuse primary --report
```
