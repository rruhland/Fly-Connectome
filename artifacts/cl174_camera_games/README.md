# CL174 · Remembering a camera helps some openings but costs a previous win

[Plan](PROTOCOL.md) · [Excluded-grip challenge](HOLDOUT.md) · [Native catalog](../../scripts/continual/camera_games.py) · [Scoring](../../scripts/continual/camera_games_score.py) · [Results](results.json)

The calibrated player gained one opening in camera order A B A B and three in B A B A against the frozen visual fit. It gained one against using the last error regardless of view in each order. **The first order missed the two-opening threshold. Restoring the nominal camera displaced one previously successful opening in both schedules.** Stop this version of the update.

| Learner | A B A B | B A B A | Nominal throughout | A B A nominal | B A B nominal |
|---|---:|---:|---:|---:|---:|
| Mean residual by view | 10 / 16 | 11 / 16 | 12 / 18 | 9 / 15 | 11 / 16 |
| Frozen visual prior | 9 / 14 | 8 / 12 | 12 / 18 | 10 / 15 | 9 / 12 |
| Last global residual | 9 / 13 | 10 / 15 | 11 / 17 | 9 / 18 | 10 / 15 |
| Last residual by view | 10 / 16 | 11 / 19 | 11 / 17 | 9 / 15 | 11 / 16 |
| Writes only from wins | 10 / 15 | 11 / 16 | 12 / 18 | 10 / 15 | 12 / 17 |
| Writes only from faults | 10 / 16 | 9 / 17 | 11 / 18 | 9 / 16 | 9 / 14 |
| Stop updating after eight | 10 / 16 | 12 / 17 | 12 / 18 | 10 / 16 | 12 / 17 |
| Cold per-view mean | 7 / 14 | 7 / 14 | 8 / 9 | 4 / 4 | 7 / 14 |
| Zero | 8 / 10 | 8 / 10 | 8 / 10 | 8 / 10 | 8 / 10 |

Each cell gives legal openings / total legal returns on 16 starts. Every column reuses the same five complete native trajectories per start. These are comparisons of alternative feedback histories, not five independent sets. The two primary schedules had median one and six and five immediate losses respectively under the proposed rule. The opponent replied to 16/16 in each. The prior action plus nearest residual by view did at least as well on the primary tests. There is no case here for averaging or for continued updates after eight.

## Credit and retention

Each decision saw one launch image from a wrist camera with a gripper-relative pose and physical tool rotation changed independently. Camera displacement is a passive optical substitution. The player then used its stereo direct controller with a single constant roll adjustment for that game. It observed only its own opening's fifth-packet impulse after selecting a movement. No future outcomes or identities enter the choice. The separate one-write audit used counterfactual outcomes after the sequence was fixed. In each primary schedule two single writes changed the next decision, with zero immediate net gains or losses. Effects at later revisits were larger.

The player won the first opening of both revisits in each primary schedule. Global last won the first and lost the second in A B A B, with the reverse in B A B A. The same advantages survived the [held-out test](HOLDOUT.md). With all writes excluded for the scored grip, the mean residual by view earned 10 and 11 openings versus 9 and 10 for global last. The last residual by view tied the mean for both openings and totals under exclusion. Those counts pool decisions from separate replays.

The nominal loss in both orders was the same failure, not independent evidence. On the return to nominal the first opening succeeded. On 5743 the arm used −.18 and the impulse estimate was +.0995 on a −.175 grip. This fault moved the next prediction on 13739 from .0697 frozen to .1633. The arm selected .18 instead of .06 and lost the opening. The pre-existing memory was available at the switch. A bad new write corrupted it. The estimated contact radius on 5743 was 83.8 mm, motivating CL175.

## Reproduction

The native catalog has 80 complete games with 4,649 reissued stroke commands, 302.25 worker CPU seconds excluding startup. All nominal and displaced launch frames agreed across the five movements, and physical prefixes through the opening cue matched. The scorer checked native scores, paid legs and commands before the comparison. Selection and analytic replays on cached observations took .165 CPU seconds excluding catalog reconstruction.

Run python -m scripts.continual.camera_games_score with PYTHONPATH=.:src. To regenerate an empty role directory from the committed allocation, run scripts.continual.camera_games with slot 0 to 3 and role zero, left, right, far_left or far_right in the CL161 environment. Parallelize different slots. Preserve the protocol, allocated shots and earlier pinned studies.
