# CL1620 · More visual texture also exposed false release cues

[Protocol](PROTOCOL.md) · [Active simulation](../../scripts/continual/ready_texture.py) · [Tests](../../tests/test_ready_texture.py) · [Room 0](room-0.json.gz) · [Room 1](room-1.json.gz) · [Room 2](room-2.json.gz) · [Room 3](room-3.json.gz)

**With extra texture the Ready detector saw every drop by the previous research start time. It also signaled on every held descent.** The existing research permission stopped every held case. No Ready cue was allowed to start movement. A clearer background does not establish that a hand released the ball.

Repeat [CL1616](../cl1616_ready_gate/README.md) with the full registration and grip detector. Change only the external camera background. Add 90 small gray squares at irregular positions on the existing simulated wall of painted ellipses. The same pattern is stationary throughout. Paint hands, paddle and ball over the wall. Apply the original exposure integration, blur, noise, compression, calibration and image rotation procedures. The changed pixels enter the regular CL1442 player as well as the independent observer. No model sees the background pattern, stage or labels except through its observations. The comparison uses four room layouts, eight drop identities and four held descents. Count each twice under the two exposure schedules.

| Measurement | Previous | With texture |
|---|---:|---:|
| Ready cue by the original start | 8 / 16 | 16 / 16 |
| Scene reference lost on drops | 7 / 16 | 0 / 16 |
| Ready cue on held descent | 2 / 8 | 8 / 8 |
| Research active on drops | 16 / 16 | 14 / 16 |
| Research active on held descent | 0 / 8 | 0 / 8 |
| Powered hits from contact two | 12 | 12 |

In the new images 10 cues preceded actual activation by 33–67 ms and four coincided. On 142002 under both clocks the observer gave a cue at 133 ms, earlier than the original 167 ms. This time the research arm remained inactive. The original offer had zero powered hits. No individual score changed. All eight held cues came at 100 ms, with six from the external view and two from paired evidence. Every held case had a grip check and no veto. The rendered fingers descend together with the ball. These small repeated simulations cannot estimate the frequency of mistakes in a physical setup.

The 1,800 five-axis command vectors include stationary holds. 418 differed across nine histories. Of those, 150 were in the two held 142036 histories, which remained at different starting positions following the previous motion. Neither issued any movement from its own origin. The first common exposure histories matched through their full overlap. Acquisition lengths differ when a player stops requesting images or never initiates play. Count those cases rather than assuming every real release will start the research motor.

The first development check caught an unexpected background override before scoring. Later checks found unequal stream lengths and a genuine drop with no activation. Preserve the common exposure schedule, check silent references separately and regenerate all four rooms. Complete actions, measurements and exposures reproduced for rooms 1–3 where earlier outputs were available. The saved records include all episodes and the observer timeline through onset or interruption. Use the original guard and test actual separation of the hand and ball on moving support, hand withdrawal, missing frames and camera displacement before changing any deployment logic.

Use the CL1616 environment with the pinned Git objects present. Run `python -m scripts.continual.ready_texture G` for each group 0 through 3 with output absent. Final generation recorded 143.12 CPU seconds. Partial generation, assertion diagnosis and reruns used approximately 250 additional CPU seconds. No live hardware or launcher was used.
