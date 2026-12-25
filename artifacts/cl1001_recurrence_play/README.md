# CL1001 · Recognizing the setup helped mostly when it returned

[Protocol](PROTOCOL.md) · [Sessions](../../scripts/continual/recurrence_play.py) · [Replay](../../scripts/continual/recurrence_play_score.py) · [Results](results.json)

**Keep the approach experimental.** Closest measured wrist view gained two pairs over each control on 36 later drops, below the required three. On an unfamiliar attachment all three produced three pairs in eight. All made one pair in four cold starts. A pair means both the second and third contact were active after the passive opening. The two-second limit leaves some flights incomplete.

| Memory | Repeat / 15 | Return after intervening setups / 13 | New / 8 | Later pairs / through fourth | Later active hits | Mean absolute tilt |
|---|---:|---:|---:|---:|---:|---:|
| Closest accepted measurement | 9 | 8 | 3 | 20 / 16 | 90 | .72° |
| Latest accepted measurement | 10 | 5 | 3 | 18 / 12 | 74 | 1.17° |
| One measurement plus visual inference | 8 | 7 | 3 | 18 / 16 | 82 | .92° |

See [CL998](../cl998_session_play/README.md) and [CL999](../cl999_retrieve_view/README.md) for the three calibration rules. Each new session began with one desk-scaled table motion and ran through ten drops and one held descent. Three attachment families appeared with one to three consecutive visits and varying camera, rotation, room and rebound. The four sessions used known mechanical families. Each learner experienced its own actions, measurements and consequences after the first difference. Only the cold starts have identical prior motion across learners. Reconstructed all 132 simulated histories and the decisions at each observation. The small number of independent sessions limits precision.

- Versus recent, closest gained three on returns and lost a repeat. All three gains were on rigid blades. Removing the strongest history erased the net pair gain. Versus one lesson it gained two with no displaced pairs and retained a gain of one after removing the strongest history. Removing the best single drop left 11 and five extra hits respectively.
- The miss on 100103 was shared. Closest alone missed 100120. No early writes or held starts. Three blade motion flags for closest, four recent and three one lesson. Peak blade path in the 100 ms after nominal return was 1.46 mm for closest. Over 41.03 matched active seconds vs recent, measured turns/s were 15.43 vs 15.69, rapid turns/s 2.75 vs 3.27 and median jerk/speed 693 vs 694. Against one lesson over 43.30 s, these were 16.21 vs 16.26, 3.23 vs 3.35 and 710 vs 718. Each method needed extra actuator replay time on three of 23 common post-play holds.
- Clearing, Ready timing, reference posture and passive opening remain assisted. No hardware authorization. Four weak held controls do not resolve [CL990](../cl990_descent_shape/README.md).

Use CL998 dependencies and run `python -m scripts.continual.native_batch recurrence_play 0 1 2 3`, then `python -m scripts.continual.recurrence_play_score`. Generation and verification used 472.20 Python CPU seconds excluding Node.
