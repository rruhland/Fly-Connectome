# Let the short-trained arm play long points

TT189's capped real practice produced more exam points reaching five than equal-dose unrestricted play, but fewer reaching 15. TT211 removes that three-return practice cap from the exact attained short bank and asks whether the arm can retain deeper rallies after learning on 32 new complete points. Ordinary replay, direct joint commands, visible observations, centered regulation hardware and continuous randomized TT37 goals stay in force. The standard full-point ceiling is 240 alternating legal returns. [Sealed practice, exam, and causal probe assignments](protocol.json)

Both compared practice histories began from the same original motor archive and earned exactly 294 attempted receives in TT189. For the extension we reuse TT187's archived first 32 ordinary live points and play every one of those initial releases and exact target draws with the short-trained learner. The future number of actual receives can differ between the two learners. The match here is the prior dose and the next 32 prescribed complete launches, not forced subsequent exposure. The short-trained learner starts at serial 516 and carries real reward updates on every point.

The before and after short-trained checkpoints both take the same frozen full exam of 16 held measurements. The measured releases are disjoint in ID and physical launch state from both 294-receive practice histories and from all 96 assigned TT187 practice points. Twelve are surviving TT180 independent assessment releases and four are TT157 assessment releases picked from the stable roster without using any per-release result. All opening and response seeds are freshly redrawn and distinct from the old ones. This makes the actual point draws fresh, not all the measured release identities. Results retain both source subgroups separately. Frozen differences require no additional exam rewards. They measure retention at the boundary, not indefinite durability.

Four fixed practice points (1, 9, 17, and 25) have an independent same-start comparison using the actual motor bank saved before the live point. Every command and event before the first divergence must agree exactly. A divergence must follow a real own reward. Thus these four can show or falsify a local effect of updates actually earned within a rally, separately from the retained exam. They do not stand in for the other 28 launches.

## Opening the scaffold produced deeper live and frozen rallies

After opening the cap, the short-trained learner earned **242** arm returns on the shared 32 full games, versus **182** for the archived unrestricted-origin learner. The short-origin learner led in both 16-game blocks (139 vs 87 and 103 vs 95). It reached 15 more often and had the longer single point. Actual exposure subsequently diverged because the longer rallies delivered more balls, not because the assignment was changed. Both active learners missed 30 legal offers. [All live points and signed controls](live.json.gz)

| Active learner on the same 32 points | Own / TT37 | Zero | At least five | At least 15 | Best | Earned fragments |
|---|---:|---:|---:|---:|---:|---:|
| 294 receives in unrestricted games, then full | 182 / 212 | 9 | 15 | 3 | 22 | 812 |
| 294 receives in short drills, then full | 242 / 272 | 8 | 18 | 8 | 31 | 1,063 |

Two exactly matching incoming offers flipped to a return and two flipped to a miss with short→open. The active ordinary/short-origin arms returned 2/13 versus 9/19 low-wing balls and 0/6 versus 0/10 low-center balls. These geometry bins use the same projected approach evaluation used in TT189. More exposure and paying opportunities on low wings did not solve low-center reception. The short arm spent 597.38 actor CPU seconds on the 32 live games versus 514.39 in the historical comparison. The whole short continuation process took 823.75 wall seconds. [Paired training, coverage and clocks](results.json)

| Fixed 16-game frozen test | Own / TT37 | Median | Zero | At least five | At least 15 | Best |
|---|---:|---:|---:|---:|---:|---:|
| Short bank before opening | 110 / 126 | 5.5 | 1 | 10 | 1 | 19 |
| Same learner after 32 full games | 158 / 174 | 9 | 1 | 10 | 3 | 27 |

The retained gain was 48 returns, with ten longer games, four shorter and two tied. Its paired mean interval spans zero (−1.375 to +7.625 across the 16 starts). Both prior measurement sources improved with the new draws (28→57 across four TT157 releases and 82→101 across 12 TT180 releases). The largest held contrast, 15343 at 1→27, contributes 26 of the net 48 gain. There were no exact same-incoming flips (18 returned by both, one missed by both). Instead the learner gained 24 returns after 5–14 prior own returns and 22 after 15–29, without any drop in the count of first or fifth returns. This is retention at this boundary and on this fixed evaluation, not permanent retention or a held head-to-head test against the later unrestricted bank. [Frozen before tape](before.json.gz) · [Frozen after tape](after.json.gz)

The final 768 rows were all earned in the 32 full games. Of those, 439 came from earlier than the most recent eight games and 329 came from the last eight. None of the original short checkpoint rows was still present. Thus continued paid experience, starting from the short bank, produced an improvement that the ordinary frozen actor could use with further updates off. It does not demonstrate that a particular old short movement was directly retained or that the recent rows alone were sufficient.

## Real updates also helped during two matched points

| Practice release | Same-bank frozen / active own returns | Prior own returns at first changed command | First changed control tick |
|---|---:|---:|---:|
| 12644 | 6 / 11 | 4 | 436 |
| 6253 | 12 / 16 | 7 | 766 |
| 12375 | 2 / 2 | No change | — |
| 5530 | 7 / 7 | 6 | 640 |

Active credit added nine actual returns across these particular four fixed probes. The two longer games both changed how the learner sent back a successful shared offer, after real credit was already possible. Neither improved by converting an exactly matching previously missed incoming ball. The native physical prefix and all signed commands through it were identical within every probe. Together with the held frozen gain, this separates genuine within-point learning from what persisted to a new point with learning off. [Exact paired actions and reward landmarks](results.json) · [Independent native CAD witnesses](native-verification.json)

Independent command-only replays reproduced both same-bank improvements, the largest held gain, and the two matched incoming live gains (2789 and 7932, both 0→2). Across the ten full replayed points, 66,704 CAD samples found zero penetrations and at least 14.89 mm signed clearance. The replays verify the actual native outcomes without supplying future states to the learner.

[Watch the same-start 12644 replay](watch-12644-frozen-vs-active.mp4) to see the six-return frozen arm on the left and the eleven-return learner on the right. Both issue the same commands through the first 436 control states. The first differing command is marked at 7.27 simulated seconds, when both have four returns. The frozen side stops at 11.02 seconds and is held while the active side continues to 18.63 seconds. The clip runs at original simulation speed, with a one-second final hold. No new training occurred in making the film. [Video, timing and source receipt](watch-12644-frozen-vs-active.json)

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt211_open_short_scaffold seal
nice -n 3 python -m scripts.experimental.tt211_open_short_scaffold train
nice -n 3 python -m scripts.experimental.tt211_open_short_scaffold before
nice -n 3 python -m scripts.experimental.tt211_open_short_scaffold after
nice -n 3 python -m scripts.experimental.tt211_open_short_scaffold probe
python -m scripts.experimental.tt211_open_short_scaffold report
nice -n 3 python -m scripts.experimental.tt211_open_short_scaffold verify
nice -n 8 python -m scripts.experimental.tt211_pair_movie
```
