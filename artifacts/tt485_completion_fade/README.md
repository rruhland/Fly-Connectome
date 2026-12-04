# TT485 · Hand over the end of a real teacher-started stroke

The pupil can finish some movements its teacher has already set in motion. It cannot yet start and finish them reliably by itself. This is a narrower result than the earlier shared-play score.

The frozen TT480 initial pupil kept its early receive and recovery controller. A new direct completion readout learned the next signed action as a correction to the actually issued preceding rate and current TT480 action. Inputs are stereo history, encoders, their measured velocity, the learner's own servo reference and recent issued commands. It sees no teacher target, candidate, ball state or future position. An analysis on separate earlier complete teacher releases showed fewer wrong signs than the executed-rate anchor alone, but those are teacher-visited states, not autonomous proof.

Four separate native practice windows lasted at most 420 controls each. In each late approach the stage-one pupil received four real controls. The teacher could then take back the resulting body, and only its actual close-phase issued actions were accepted as supervision. There were 64 student challenge clocks and 209 new fitted rows. The unchanged archive supplied the other 4,656 rows. All 15 real legal returns and 12 powered replies obtained within the practice windows remain recorded. The final model was fitted once before opening either assessment. The independent held set used neither the tutor nor a near planner.

## Short assisted comparison

Four fresh launches were paired under the same qualified TT478 opponent. Every assisted arm had the same 540-control maximum. Counts from capped points are paid returns so far, not natural final rally lengths.

| Receiver schedule | Legal / offered | Powered | Teacher controls per actual offer | Capped points |
| --- | ---: | ---: | ---: | ---: |
| First six pupil, then ordinary teacher | 20/22 | 18 | 36.0 | 4/4 |
| Learned late completion | 7/11 | 7 | 20.5 | 1/4 |
| Learned earlier completion | 5/9 | 5 | 17.3 | 0/4 |
| Same late cut, untrained issued-rate anchor | 4/8 | 4 | 21.4 | 0/4 |

All seven late and five earlier learned returns were truly paid with the pupil's completion action at the native contact and no teacher action in the six actual commands ending at that contact. On **13237**, the learned late role and reference teacher both reached the same cap with five answered returns. Teacher duty fell from **212 to 131 controls**, and the learned tail owned all five actual strikes. The same-cut untrained anchor paid three on this start. On 4699 the learned late completion also gained an exact same-arrival legal return that the same-cut anchor missed. These are physical gains in partial control, not full autonomy. Earlier fading materially shortened the aggregate performance.

## Full autonomous comparison

Eight different new starts ran to their native referee decisions. Both roles had no constructed near expert and zero near planning calls. The inherited TT480 pupil scored **14/22**, median one and three zeros. Adding the completion specialist scored **5/13**, median zero and five zeros. All eight opening arrival fingerprints matched. One exact previously missed opening (12207) now paid and drew a real answer, while three exact previously paid openings were lost. Six- and three-return incumbent points ended at zero after the new residual. Do not promote the full autonomous endpoint.

Independent command-only replay reproduced the native events and placements for both capped 13237 arms and the 12207 autonomous rescue. There were no CAD penetrations across 10,294 sampled physical states. The maximum-count shared-play result is still only assisted. Removing enough expert action to start a stroke without its already enacted motion remains unsolved. [Results and exact receipt counts](results.json) · [Independent signed playback](native-reissue.json)

## Reproduction

```sh
python -m scripts.experimental.tt485_completion_fade train --core 1
python -m scripts.experimental.tt485_completion_fade assisted --core 1
python -m scripts.experimental.tt485_completion_anchor run --core 1
python -m scripts.experimental.tt485_completion_fade held --core 1
python -m scripts.experimental.tt485_completion_report reissue --core 1
```
