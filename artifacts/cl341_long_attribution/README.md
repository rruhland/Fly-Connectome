# CL341 · Separating early optical errors did not replicate

[Protocol](PROTOCOL.md) · [Games](../../scripts/continual/long_attribution.py) · [Independent replay](../../scripts/continual/long_attribution_replay.py) · [Audit](../../scripts/continual/long_attribution_score.py) · [Results](results.json)

Each policy carried its own history through 16 complete starts and then began a second independent 16. All use CL338 recovery, regular surface, standard actuators, external stereo and the same learned motor. The 32 development opening IDs differ from CL340, CL310 and the 103 practice starts. These are familiar launches from other experiments. All four controls had median one.

| Surface history | Returns by panel | Total | Zero | Best | Later contacts / legal / offers | Own-half endings |
|---|---:|---:|---:|---:|---:|---:|
| Separate early revision | 13 / 27 | 40 | 13 | 7 | 36 / 21 / 40 | 21 |
| Original | 18 / 18 | 36 | 12 | 4 | 25 / 16 / 36 | 17 |
| Frozen | 15 / 23 | 38 | 12 | 6 | 30 / 18 / 38 | 20 |
| Robust weighting | 18 / 29 | 47 | 11 | 7 | 41 / 26 / 47 | 19 |

Against original the revised memory saved one opening and displaced two, lengthened six streaks and shortened ten. Against frozen these numbers were one, two, six and seven. Removing the single largest gain changed the pooled advantages from +4 and +2 to −1 and −3. Versus robust it saved no openings and displaced two. Robust is an exploratory leader. No change qualifies. End this attribution variant. Eleven of the thirteen revised immediate failures landed short.

Public histories reproduced every decision and independent native replay confirmed every streak. Each policy received one unplayable initial feed, counted zero, then continued. No opponent misses on 161 legal arm returns. CL312 flags multiple changed dimensions on 33/40, 28/36, 29/38 and 37/47 later offers respectively. This small development set cannot certify opponent reliability or area coverage. The results contain per-start scores, first action differences, memory estimates and observed changes.

Separate policy p99 was 1.14 ms over 7,729 ticks with no policy calls over 16.67 ms. Including camera processing, p99 reached 58.35 ms with 1,352 overruns under concurrent simulation. Full camera latency remains unresolved. 1,385.83 CPU seconds for completed live and witness workers. Under CL161 settings use `python -m scripts.continual.native_batch MODULE 0 1 2 3` then slots 4–7 for each of `long_attribution` and `long_attribution_replay`, then `python -m scripts.continual.long_attribution_score`.
