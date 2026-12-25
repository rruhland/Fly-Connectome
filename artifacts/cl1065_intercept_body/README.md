# CL1065 · Changing the learned stroke improved returns and movement on altered arms

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/intercept_body.py) · [Audit](../../scripts/continual/intercept_body_score.py) · [Results](results.json) · [Tests](../../tests/test_intercept_body.py)

Use 12 reused CL624 starts disjoint from the CL908 training launches. The earlier CL523 roster included training launches for this new motor. Reissue [CL1061](../cl1061_opening_sample/README.md) preparation experience before each game. This gives eight commands and nine observed positions on the same hidden response from a separate simulation branch. Four profiles alternate as in CL1059. Every player updates arm estimates during play and retains optical revision across games.

| Motor and earlier response memory | Total | Median | Best | Immediate faults | First four gain MAE | Optical writes |
|---|---:|---:|---:|---:|---:|---:|
| Rolling + four bounce lessons | 32 | 2.5 | 5 | 0 | .069 | 44 |
| CL909 + four bounce lessons | 48 | 3 | 10 | 0 | .075 | 60 |
| CL909 + bounce and subsequent games | 49 | 3.5 | 10 | 0 | .065 | 61 |
| CL909 + no earlier response memory | 59 | 4 | 11 | 0 | .109 | 71 |

With identical preparation and bounce lessons, [CL909](../cl909_intercept_games/README.md) gained 16 returns, eight without its largest advantage. This changes the entire stroke including its handling of placement. Adding past games gained one return and lost two without its best launch. Starting each game with only the brief sample gave the highest scores despite less accurate initial estimates. The learner received no setup labels. No response mechanism qualified as an improvement. This comparison cannot determine whether the preparation itself helped.

## Smoothness and verification

| Player | Median opening jerk / speed | Issued jerk / speed | Joint RMS speed | Joint jerk / speed | Median peak stroke / recovery jerk |
|---|---:|---:|---:|---:|---:|
| Rolling | 1027 | 2002 | 2.35 | 1057 | 6468 / 9836 |
| CL909 fixed | 501 | 1794 | 2.36 | 967 | 4988 / 9299 |
| CL909 combined | 498 | 1749 | 2.46 | 936 | 3929 / 9207 |
| CL909 sample only | 508 | 1747 | 2.48 | 936 | 4328 / 9166 |

Opening measures the first 20 observations after the first stroke cue. Full-game averages weight each start equally and exclude transitions across re-serves. Issued rates are normalized before the hidden drive. Joint speed is rad/s, jerk is rad/s³ and the ratios are per second squared. The recovery still shows sharp movements. No physical settling conclusion.

Native replay verified 48 complete games and each actual command. All 188 returns received replies, 146 with multiple dimensions changed under the existing audit. The four conditions share starts. This assisted development roster establishes neither a new milestone nor full coverage. CL909 uses a learned readout of integrated movement and velocity with a smooth decoder, assisted forecast, cue and recovery.

Run `python -m scripts.continual.native_batch intercept_body 0 1 2 3`, repeat with slots 4–7, then `python -m scripts.continual.intercept_body_score`. Recorded Python CPU 865.26 seconds.
