# Watching the two learned practice rallies through their natural endings

The motor-policy search stopped an individual training point when the arm made five legal returns and the opponent physically answered the fifth. Two different candidate controllers turned zero-return practice starts into five answered returns. We reissued each original starting condition with each corresponding policy and let the native referee end the point. Both runs reproduced every previously saved command and referee event through the original cutoff. The near arm generated each command from camera and body feedback. There was no practice teacher or near-side planner.

| Practice start | Original arm / opponent returns | Learned arm / opponent returns | Learned game duration |
|---|---:|---:|---:|
| 15386, generation five candidate | 0 / 1 | 8 / 9 | 14.29 s |
| 3866, generation six candidate | 0 / 1 | 5 / 6 | 9.55 s |

The 17.5-second video shows the original and trained versions of 15386 consecutively at simulation speed. Separate replays for filming reproduced the complete native events and placements of both points. The same opponent seed and opening were used. The opponent responded to the arm throughout each point. [Watch the comparison](15386/same-start-before-after.mp4) · [15386 results](15386/results.json) · [3866 results](3866/results.json)

These were practice inputs used to score and select the two respective candidates. On a separate 12-start validation panel, the original controller earned 30 powered replies. The strongest changed controller earned 26, with a median of one arm return compared with the original 1.5. The fresh 20-start final panel was reserved and left unused. A general improvement cannot be inferred from the two filmed or replayed examples. [Full optimization and validation results](../README.md)
