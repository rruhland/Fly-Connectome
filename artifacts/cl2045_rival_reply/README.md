# CL2045 · Learn a high stroke from the opponent’s actual reply

**Keep the original stroke.** Of four alternatives, one tied on earned successor returns and three lost ground. The tie included three saves and three displaced wins. Two of the 23 originally legal returns were lost by the immediate-only movement when the tracker and controller responded. Stop before testing the next history.

[Protocol](PROTOCOL.md) · [Movement and reply rules](PRACTICE.md) · [Practice data](movement.npz) · [Action bank](bank.json) · [Decision](development.json) · [Results](summary.json) · [Checksums](files.sha256)

## What changes in this experiment

A legal stroke can leave an awkward ball to return next. In an exploratory look at both [CL2017](../cl2017_rival_guarded/README.md) histories, the high front and high rear movements left 22 visible replies on earlier and 30 on next. The player handled 17 and 24 legally. Both histories are reused development evidence. These results informed the choice of the stroke family.

[CL2000](../cl2000_rival_pressure/README.md) changed wide strokes to reduce high, slow departures. Its earlier full-game gain depended on one game and seven games had table intersections. [CL2004](../cl2004_rival_center/README.md) identified late notice and insufficient motion on difficult follow-ups. [CL2013](../cl2013_rival_share/README.md) revised a wide drive after the cue, improving isolated outcomes with a motion cost. CL463 used delayed credit on experienced actions. Here each eligible historical high cue supplies **several paired movements against the actual reactive opponent**, with observations flowing through the next stroke. The outcome includes the changed arm, recovery, partner, vision and next controller. It cannot isolate the contribution of any one of these.

## Acquiring direct arm movements

The [actor](../../scripts/continual/rival_reply45.py) reshapes five joint rates around an estimated meeting time. It applies coordinated angular and velocity changes under a smooth 26-read window centered four reads before meeting. Lateral and wrist rotation follow the sign of the public forecast. The existing high path keeps its internal reference. The arm and later controller use the actual resulting movement. Commands stay within ±.8. A single high movement changes per branch. No simulator state, reward truth, opponent request or action search enters the player.

On all 24 earlier high cues, [native practice](../../scripts/continual/rival_reply45_screen.py) used 209 options and the same recorded underlying commands through recovery or 46 reads. Each candidate received a nominal and two perturbed grades, changing cue ball height by ±1 mm with the same commands. Across 15,048 grades, the original movement recorded 23 nominal awards and 15 legal at all three heights. Twenty options met the current-return, movement and distinctness criteria. [Selection](../../scripts/continual/rival_reply45_bank.py) kept the immediate-only comparator and three movements with different physical effects. This first screen omits feedback after movement changes. Its checks concern landing and command variation. Clearance is tested in the next stage.

Average changes over common nominal legal returns. The final landing coordinate uses the sign of the initial forecast to combine sides. Values describe this first screen alone.

| Action | Three-height legal | Forward, m/s | Vertical, m/s | Depth, m | Lateral, m |
|---|---:|---:|---:|---:|---:|
| Original | 15 | 0 | 0 | 0 | 0 |
| 167, immediate-only | 18 | −.037 | −.047 | −.028 | +.027 |
| 105 | 16 | +.150 | −.042 | +.054 | +.098 |
| 130 | 16 | +.042 | −.114 | −.016 | +.113 |
| 1 | 16 | +.078 | −.021 | +.027 | +.044 |

## Paired reactive practice

At a committed high cue, restore the simulator, TT2260 opponent, public tracker and movement history with a [CL1920 snapshot](../../scripts/continual/reach_tolerance_panel.py). [Branch the response](../../scripts/continual/rival_reply45_fork.py) on the unchanged court. The original launch and history are identical. Each changed movement can alter the outgoing ball, partner plan, actual incoming trajectory, new camera observations and later actions. The branch ends on the next learner payment or a native terminal event. The opponent decides using the original law. Its failure to answer earns zero successor credit.

Each branch checks the signed distance from the animated arm and paddle to the court and other links at 480 Hz with a separate CAD model. The original branch must match archived observations, joint commands, events and the opponent request. [Independent command replay](../../scripts/continual/rival_reply45_reissue.py) reads public packets, angles, references, receipts and the existing six-value overhead forecast. The reactive simulator renders the original camera inputs. The separate command checker takes the stored forecast as given since branch files omit raw RGB frames.

A point can contain several high drives. We restore each from the original history. The reported totals add local payment opportunities and can include a stroke as both a successor and a later first stroke. They cannot be read as full-game scores. The [paired decision](../../scripts/continual/rival_reply45_score.py) groups all cues from each original game for omissions. It checks current displacement, opportunity counts, fallback use, response speed, spin and width before comparing total awards. Results on the same primary request are shown separately. The hindsight count of possible saves describes the action bank and does not select a movement. No fresh launch, altered opponent, hardware or live operation.

## What happened in 120 continuations

Current and successor columns count legal returns out of 24 eligible starts across 15 games. Reply counts how often the opponent delivered a legal ball after the first stroke. Gains and losses are successor awards traded against the original. The last column restricts this trade to delivered replies with both primary targets selected and equal.

| Movement | Current | Reply | Successor | Gains / losses | Common primary gains / losses |
|---|---:|---:|---:|---:|---:|
| Original | 23 | 22 | 17 | — | — |
| 167, immediate-only | 21 | 21 | 15 | 4 / 6 | 2 / 4 |
| 105 | 23 | 23 | 16 | 5 / 6 | 4 / 6 |
| 130 | 23 | 23 | 17 | 3 / 3 | 2 / 3 |
| 1 | 23 | 23 | 13 | 3 / 7 | 2 / 7 |

Only action 130 tied. It gained a successor on game 3 by restoring a reply via the opponent's repair option. The opponent previously missed. The other gains came on games 7 and 20 against the same primary request. Games 9, 14 and a second opportunity on 20 lost a successor. Thus two games gained and two lost, with the two changes on 20 cancelling. Removing the largest game gain left a deficit of one. Omitting each game's reactive rewards selected the original on 13 games and 130 on games 9 and 14, losing both of those held comparisons. The bank still shared earlier movement practice.

For action 130 the 21 same-primary responses showed median absolute changes of .670 m/s in opponent speed, .058 m in lateral bounce and .150 m in bounce depth. The laws were responsive. With hindsight, one or more alternatives saved four of those 21 opportunities and one or more alternatives lost eleven. This is a warning against choosing actions from successful examples alone. The available controls cannot use future knowledge of which options will work.

All five treatments touched the initial ball 24 times. The frozen-command screen missed the two actual current losses for action 167. On game 18, follow-up 9, the optical packet and rate first differed from the original packet and the frozen-change rate on read 24, well before contact on read 40. The nominal frozen tape had returned legally. Game 23, follow-up 1, saw rate divergence on read 20 and changed optical evidence on read 32. Across the four changes, 58/96 histories had a changed ball packet before the earlier contact and 10/96 had a command differing by more than 1e−8 from the frozen additive waveform on that window. Both measured position and changing vision can alter high-stroke revisions.

## Response coverage and costs

Observed opponent pressure is conditional on a delivered reply. Width is lateral bounce RMS. Speed and spin are median magnitudes at departure. The last columns give measured jerk per unit speed and rapid turns per second over each continuation. These windows vary with completion. Comparable pre-contact windows and issued movement costs are in the results.

| Movement | Fallback | Width, m | Speed, m/s | Spin, rad/s | Jerk / speed, s⁻² | Rapid turns / s |
|---|---:|---:|---:|---:|---:|---:|
| Original | 1 | .253 | 5.55 | 18.21 | 788 | 5.24 |
| 167 | 2 | .236 | 6.04 | 21.03 | 847 | 5.47 |
| 105 | 1 | .249 | 5.66 | 15.62 | 822 | 5.02 |
| 130 | 1 | .220 | 6.00 | 17.00 | 834 | 5.09 |
| 1 | 1 | .249 | 5.91 | 18.69 | 806 | 5.24 |

The original and changed movements produced no departures in the slow, high category used by CL2000 for wide drives, under 2.70 m/s forward and over 3.60 m/s vertical. This study concerns moderate-speed high returns and their difficult successors. It does not resolve how to improve that specific slow, high family. All four changes cleared the pressure thresholds. 167 also failed the immediate and fallback checks. A sample this small cannot establish real-world coverage. No negative signed distances over 149,633 CAD checks. The closest sampled distance was 4.41 mm. This cannot certify continuous clearance, complete-game safety or hardware operation.

The locked rule retained stock. No next-history motor trial or full-game qualification followed.

## Reproduction

Use the CL1725 environment. All 18,720 public commands matched independently. The successful pipeline used 737.20 CPU seconds, including 215.32 for screening, 506.36 for reactive practice and 10.64 for public reissue. Excludes pilot attempts, tests and repeat checks. During the unchanged pilot the initial construction of the ordinary controller needed its original acquisition context, and native event tuples needed conversion to JSON lists for comparison. Both were fixed before changed practice.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 1 .venv/bin/python -m pytest -q tests/test_rival_reply45.py
sha256sum --check artifacts/cl2045_rival_reply/files.sha256
```

To regenerate in a separate checkout, keep only PROTOCOL.md and PRACTICE.md in this artifact folder and use the same environment. Times and derived hashes can change.

```sh
set -e
taskset -c 1 .venv/bin/python -m scripts.continual.rival_reply45_screen
taskset -c 1 .venv/bin/python -m scripts.continual.rival_reply45_bank
taskset -c 1 .venv/bin/python -m scripts.continual.rival_reply45_fork
taskset -c 1 .venv/bin/python -m scripts.continual.rival_reply45_trial earlier
taskset -c 1 .venv/bin/python -m scripts.continual.rival_reply45_reissue earlier
taskset -c 1 .venv/bin/python -m scripts.continual.rival_reply45_score development
taskset -c 1 .venv/bin/python -m scripts.continual.rival_reply45_score summary
```
