# Let the short-trained arm play long points

TT189's capped real practice produced more exam points reaching five than equal-dose unrestricted play, but fewer reaching 15. TT211 removes that three-return practice cap from the exact attained short bank and asks whether the arm can retain deeper rallies after learning on 32 new complete points. Ordinary replay, direct joint commands, visible observations, centered regulation hardware and continuous randomized TT37 goals stay in force. The standard full-point ceiling is 240 alternating legal returns. [Sealed practice, exam, and causal probe assignments](protocol.json)

Both compared practice histories began from the same original motor archive and earned exactly 294 attempted receives in TT189. For the extension we reuse TT187's archived first 32 ordinary live points and play every one of those initial releases and exact target draws with the short-trained learner. The future number of actual receives can differ between the two learners. The match here is the prior dose and the next 32 prescribed complete launches, not forced subsequent exposure. The short-trained learner starts at serial 516 and carries real reward updates on every point.

The before and after short-trained checkpoints both take the same frozen full exam of 16 held measurements. The measured releases are disjoint in ID and physical launch state from both 294-receive practice histories and from all 96 assigned TT187 practice points. Twelve are surviving TT180 independent assessment releases and four are TT157 assessment releases picked from the stable roster without using any per-release result. All opening and response seeds are freshly redrawn and distinct from the old ones. This makes the actual point draws fresh, not all the measured release identities. Results retain both source subgroups separately. Frozen differences require no additional exam rewards. They measure retention at the boundary, not indefinite durability.

Four fixed practice points (1, 9, 17, and 25) have an independent same-start comparison using the actual motor bank saved before the live point. Every command and event before the first divergence must agree exactly. A divergence must follow a real own reward. Thus these four can show or falsify a local effect of updates actually earned within a rally, separately from the retained exam. They do not stand in for the other 28 launches.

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
```
