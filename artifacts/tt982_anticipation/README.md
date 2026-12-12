# Anticipate a later optical reading during recovery

[Plan](protocol.json) · [Measurements](readings.json.gz) · [Summary](summary.json) · [Code](../../scripts/experimental/tt982_anticipation.py)

Learn a local linear correction to a straight-line estimate of width and time of travel. From a public packet during recovery, predict what the camera will project when it sees the ball cross y = 0.10 m. Use only earlier outcomes for memory. Both wins and misses supply future camera targets. Play through the recorded TT905 observations and then TT919, TT934, TT957 and TT969. Compare carrying memory, locking it at the end of TT905 and starting from scratch on mixed play.

| Absolute error in control periods | Valid pairs | Constant velocity | Empty then learn | Earlier, locked | Earlier, keep learning |
|---|---:|---:|---:|---:|---:|
| TT919 | 60 | 2.218 | 1.601 | 0.828 | 0.804 |
| TT934 | 74 | 2.084 | 0.889 | 0.682 | 0.681 |
| TT957 | 116 | 2.254 | 1.095 | 0.951 | 0.905 |
| TT969 | 126 | 2.104 | 0.852 | 0.828 | 0.740 |
| All mixed | 376 | 2.164 | 1.054 | 0.837 | 0.789 |

Earlier experience helped most on the first mixed block. Mean width error on all mixed pairs was 12.7 mm for the carried predictor, compared with 13.4 mm for empty. This is earlier learning of a perceptual estimate. It does not measure true contact time or a motor benefit.

On all 416 mixed approaches including missing views, the carried learner gave five alerts, four correct, four or five frames earlier. These identified four of the five TT981 misses, but only four of eleven actual fast right cues. The empty learner also detected these four and gave no false positive. On 2,978 TT905 approaches the carried learner gave two alerts including one false positive. Stop the specialist trigger for insufficient recall. The early observations are from the stored 14 pre-onset frames. Live recognition would also have to handle earlier packets outside that window.

Run `python -m scripts.experimental.tt982_anticipation run`. Observation replay took eight CPU seconds.
