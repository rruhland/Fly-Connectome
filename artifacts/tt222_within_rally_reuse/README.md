# TT222 testing learning during an actual rally

## Result

Active learning scored **114 against 107** with both stores frozen. The six changed points split three wins and three losses. Removing the largest win left **−13**, so the preassigned block-three replication did not run. Every assigned start counted. Neither arm happened to score zero in these 12 games.

| Release | Active | Frozen | Own scores before first action change | Exact common incoming offers |
| --- | ---: | ---: | ---: | ---: |
| 9129 | 11 | 5 | 3 | 4 |
| 14540 | 29 | 9 | 5 | 6 |
| 9246 | 10 | 11 | 8 | 9 |
| 13485 | 13 | 8 | 5 | 6 |
| 3905 | 19 | 38 | 15 | 16 |
| 14429 | 6 | 10 | 4 | 5 |

In all six diverging points, both arms hit and earned the last shared incoming ball, but sent it to different actual far-table landing coordinates. Both received real replies. Across all **78 exact common arriving balls**, there were no rescued failures and no lost successes. This is causal evidence that immediate memory writes changed which rally followed a successful stroke. It is not evidence of a repeatable return gain or of improved execution on the same arriving ball. The joint ablation does not tell whether new motor fragments or new reuse labels drove the differences.

Every active branch matched its factual TT216 actions, referee events, placement history, search receipt and memory digests. The final post-84 bank matched the canonical snapshot byte for byte, SHA256 `3dafd547292270618ec6392671696faad6a22490f1ff294704000c423a6f6d65`.

Compared with two unshared paths, TT212 skipped **3,701 of 11,705 stereo exposures (31.6%)** and **3,124 of 23,397 actual plant intervals (13.4%)** after charging fork replay. It reused 1,317 of 1,546 eligible second-arm batches during shared ticks, covering 12,113 candidate rows. Paired execution took 438.3 process CPU seconds. TT222 did not repeat frozen points unpaired to obtain an independent CPU baseline.

## Protocol and reproduction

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
