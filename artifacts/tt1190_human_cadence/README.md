# TT1190 · Human rally timing and the TT905 simulation

The simulated opponent hit again after a median **1.596 seconds**. In five
human recordings the median was **1.150 seconds**. The simulated opponent
also varied the time available for successive replies less at the upper tail.

| Elapsed time in seconds, 10th / 50th / 90th percentile | Humans (205 sequences) | TT905 (2,923 sequences) |
|---|---:|---:|
| Same player's consecutive strikes | 0.800 / 1.150 / 1.475 | 1.500 / 1.596 / 1.683 |
| Second incoming strike to reply | 0.358 / 0.525 / 0.763 | 0.582 / 0.673 / 0.746 |
| Second incoming bounce to reply | 0.083 / 0.150 / 0.347 | 0.229 / 0.263 / 0.298 |
| Absolute change in strike-to-reply duration | 0.008 / 0.067 / 0.297 | 0.010 / 0.056 / 0.150 |

Each sequence consists of four alternating racket contacts A, B, A, B.
For example, the final row compares the first A-to-B duration with the
second. In 71 human sequences A changed technique (e.g. push to loop).
There the median absolute change in duration was 0.175 seconds. A switched
between forehand and backhand in 63 of the 205 sequences. These labels do
not measure spin, speed or lateral placement.

## Sampling and limits

The [Extended OpenTTGames annotations](https://github.com/moamal01/table_tennis_data/tree/36471a76b969a0340df59258a813bf8214e68e7c)
use fixed side-view full-HD video at 120 frames per second. The annotators
choose the next frame for an event between frames (8.33 ms per frame).
Both directions contribute. Use all five training files. Some test clips
lack bounce annotations. Require one bounce between each pair of strokes,
ignore the bare net marker, and break on serves, point endings, unrecognized
events or repeated sides. Sequences overlap and long rallies contribute
more samples. Counts per recording are 61, 74, 14, 5 and 51.

In all 48 [TT905 carry sessions](../tt905_confirmation/README.md), A is
the simulated TT478 partner and B the simulated arm. Pair consecutive
deliveries within each point only. Both replies require contact, including
a final contact that subsequently goes out. Conditioning on contact omits
missed balls. Neither sample estimates the probability of a successful
return. Times use simulation seconds and annotated video seconds.

Use these distributions to check whether a drill covers short intervals
and abrupt changes in available time. The videos cannot establish what a
physical SO101 can reach or how much time its controller needs. The arm
can observe the incoming flight before the bounce. Hardware latency,
actuator speed, reach and table geometry require separate validation.

## Source and reproduction

[Source repository and label definitions](https://github.com/moamal01/table_tennis_data/blob/36471a76b969a0340df59258a813bf8214e68e7c/README.md)
by moamal01, [extension paper](https://arxiv.org/abs/2512.19327), original
OpenTTGames by R. Voeikov et al., [TTNet](https://arxiv.org/abs/2004.09927).
The [source license](https://github.com/moamal01/table_tennis_data/blob/36471a76b969a0340df59258a813bf8214e68e7c/LICENSE)
and the human data aggregates here are [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Changes consist of filtering events, differencing timestamps, counting
transitions and computing percentiles. No videos or raw labels are included.

Run `python -m scripts.experimental.tt1190_human_cadence` from the repository
root to regenerate [the summary](summary.json) on stdout. The
[script](../../scripts/experimental/tt1190_human_cadence.py) reads five
small JSON files at the pinned revision and local TT905 logs.
