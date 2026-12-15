# CL088 · Switching the racket and camera angle together

[Protocol](PROTOCOL.md) · [Roster](../tt2402_cl088_roster/allocation.json) · [Native runner](../../scripts/continual/grip_switch.py) · [Learner and audit](../../scripts/continual/grip_switch_score.py) · [Results](results.json)

**A cold learner kept two more opening shots alive than one that forgot between games.** It still lost nine games without contacting the final ball. Even picking the best recorded game in hindsight on every start would give a median of one and three immediate failures. This is a ceiling for these four policies on these starts. It says nothing about the best achievable stroke.

| Policy | First 4 | Next 12 | Total | Median | Immediate failures |
|---|---:|---:|---:|---:|---:|
| No correction | 3 | 12 | 15 | 1 | 6 |
| Learn each game from scratch | 3 | 12 | 15 | 1 | 6 |
| Cold recall by apparent angular size | 4 | 15 | 19 | 1 | 4 |
| Same learner, four consecutive starts per tool | 4 | 15 | 19 | 1 | 4 |
| Last reading regardless of grip | 2 | 2 | 4 | 0 | 13 |
| Raw red pixel count | 4 | 10 | 14 | 1 | 6 |
| Prior CL087, keep learning | 5 | 15 | 20 | 1 | 3 |
| Prior CL087, frozen | 5 | 15 | 20 | 1 | 3 |
| After game only, both outcomes | 4 | 15 | 19 | 1 | 4 |
| After game only, wins | 4 | 15 | 19 | 1 | 4 |
| After game only, faults | 3 | 15 | 18 | 1 | 4 |
| Known direction, diagnostic | 5 | 15 | 20 | 1 | 3 |

First four means first encounter with each of four tools, including for blocked order. Cold recall passed the limited pilot gate. It changed 14 openings relative to reset, saved launches 14809 and 14416 and displaced no opening win. Later play differed. Four streaks lengthened by eight returns in total and three shortened by four. On individual attachments the changes were 0, −1, +1 and +4. Under blocked order all 16 action sequences matched their interleaved counterparts. The first two starts sufficed to separate two groups by sign. This is a mild test of retention and does not show recall of four distinct movement magnitudes.

**What did each source teach?** The first positive reading came from a win on 3204. A fault on 6692 supplied the first negative reading. This changed play on the other negative attachment at 14611 but won the same one return as wins alone. Fault-only and win-only both saved two openings over zero, with no displaced openings. Combining them did not establish complementary benefit. Prior experience added only one first-round return, below the required two. Both warm versions duplicated the known-direction control throughout. There is no gain here from continuing to update a good prior.

**How it works.** Four new twist angles at 98 mm and four orientations of a simulated compact gripper camera at 384 × 288 and 124° vertical field of view. This uses the CL037 optical pose, with no bracket dynamics change. Two external views still track the ball. At launch measure the red blade's solid angle by summing pixel contributions adjusted for viewing direction. Use the closest stored log area within .04. Recall the sign, move the wrist target .12 rad oppositely, and otherwise learn within play from the first usable outgoing track. After play record that game's first measured sign with this image feature. The single-outcome comparisons wait until the end of each game to admit their first eligible measurement. No aperture rotation, tool label, alternate action or hidden state goes into the policy.

**Audit.** Sixteen fresh starts and four complete native traces per start covered each possible decision at launch, costing 265.54 CPU seconds of native play. The learner runs over these records in order. Each start uses exactly one whole game and its own resulting public feedback. The scorer checks identical wrist images and opening histories, the common initial motor state, TT462 counts, 3,640 control ticks, measurements and updates. These comparisons share inputs. They are exact replay within the recorded policy family, with no new native run per memory variant.

TT2260 replied on 19/19 cold returns, 18 with the first target choice and one with the third. One arc delivery lacked preview proof. There were 12 regular, five depth and two arc returns. The player returned 4/5 deep and 3/14 shallow, 5/12 with multiple changes and 2/4 on repeated multiple changes. Only three terminal faults produced usable twist estimates. Seven had racket contact and nine lacked it, including one fixture collision. The stand has no independent reach qualification and the opponent sample is small.

Run the scorer with the original CL087 and CL088 folders present. For new simulations in a separate clean copy keep the allocations and move the four CL088 case directories aside. Use the native command once per slot 0 through 3 and role zero, positive, negative and reset.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.grip_switch 0 reset
.venv/bin/python -m scripts.continual.grip_switch_score
.venv/bin/python -m pytest -q tests/test_grip_switch.py
```
