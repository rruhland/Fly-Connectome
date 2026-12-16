# CL348 · A better way to move, with no net online gain

[Protocol](PROTOCOL.md) · [Live player](../../scripts/continual/center_play.py) · [Replay](../../scripts/continual/center_replay.py) · [Verification](../../scripts/continual/center_play_score.py) · [Results](results.json)

**The new motor doubled total returns against the same online baseline.** The center comparison from CL347 was locked unchanged before playing 16 different development openings in four groups of four. Every game continued until an actual arm failure. The online player carried surface memory across each group, the frozen player retained only prior practice. First offers in each new group were identical under the two center players. These familiar launches do not qualify for the 24-start milestone.

| Player | First eight / last eight | Total | Median | Zeros | Best |
|---|---:|---:|---:|---:|---:|
| CL338 outbound, empirical | 8 / 10 | 18 | 1 | 6 | 5 |
| CL340 separated errors | 11 / 12 | 23 | 1 | 4 | 4 |
| Center, empirical | 17 / 19 | 36 | 2 | 1 | 5 |
| Center, frozen | 15 / 21 | 36 | 2 | 1 | 9 |

Against the previous empirical player the center readout gained five opening wins and displaced none. Each half gained nine returns. The pooled gain after removing the largest improvement was 13. Against CL340 it gained three opening wins with no losses and 13 returns overall. CL338 holding totaled 22. Keep center as the stronger motor baseline. Its joint posture and clock correction is designed. Earlier experience supplies the camera forecast, contact library and body map.

**The online estimate failed its comparison.** Each player outscored the other on three starts. On one launch online made one return versus nine frozen. The first eight favored online by two, the last eight favored frozen by two. No opening outcomes differed. The online run had 52 public measurement updates across 52 offers and the frozen run had zero updates. Updating the surface belief changed behavior without establishing retained benefit.

All decisions were reproduced from public histories and every native result replayed. The opponent answered 35 of 36 online returns and all 36 frozen returns. It used the first choice on those later offers. The audit found multiple changes on 31/35 and 28/36, respectively. These samples cannot certify opponent coverage or reliability. The online arm contacted 29 of the 35 later offers and legally returned 20. One opponent miss after three returns led to a replacement serve. The count stayed at three and the arm added two, ending at five.

The initial attempt stopped when reserve ID 9640 lacked its trajectory in the opening-only deck. The repeated runs populated the original reserve IDs in order from the measured feed file, keeping the original CL338 driver and card seed. The independent replay rebuilt the shots and checked counts. The CL341 randomized continuation convention differs. No affected historical score was changed.

Over 5,764 online decisions the policy p99 was .68 ms with a maximum of 6.29 ms. The camera-inclusive p99 under concurrent simulation was 40.06 ms with 890 control windows over 16.67 ms. No real-time camera or hardware claim. The two final live runs and replays took 482.07 worker CPU seconds excluding builds, scoring and the interrupted run.

In a scratch checkout with CL161 settings, run `python -m scripts.continual.native_batch MODULE 0 1 2 3` for `center_play` then `center_replay`, then again with slots 4–7. Run `python -m scripts.continual.center_play_score` and `pytest tests/test_offer_effects.py`.
