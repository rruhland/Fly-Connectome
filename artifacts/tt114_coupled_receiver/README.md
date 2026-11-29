# Learn the receiver from the body that actually arrives

TT106 could make different early preparations, but each of six exact downstream motions failed when merely started from the resulting later body. Re-teaching one release paid a new rim return. The question here is whether a genuinely different reached arm state can acquire its own whole receiving behavior across ordinary physical exchanges. The motor command limits, installed TT84 canted body, ready position, optical rig, scoring, opponent policy and random-draw law do not change.

TT43 reached an intermediate fixed hub on the original clamp, but the optical pilot scored 1+1 versus 5+10 and did not transfer the exact-coach low rescue. TT69 moved the fixture and found physically paid motions, then lost routine first returns when borrowing them early. TT81 changed only preparation on that translated body and kept the old late policy. It made the same 1/6 low and 5/6 routine returns as its controls. TT57's posture-value fit from observational history did not generalize. This test keeps one installation and compares two continuations of the same attained alternative preparation, with different downstream memories and identical practice allocations.

The alternative is an early elbow fold. Four separate physically scored TT106 corrections reached −1.50 to −1.70 rad around visible y = −0.2 m while preserving the ordinary installed links and actuator limits. The teacher paths came from independent right-wing, central and left-shoulder practice releases. An alternate receiver promotes that encoder region during the inbound camera phase and uses its own physically observed rate/pose aftermath, not a replayed preparation tape. The switch point is evaluated from the RGB flight fit, and the current preparation lasts through the receipt. The player never reads ball truth, collision events, or future placements. The observer measures actual joint position, rate and previous reference throughout the stroke. Reward opens the trained memory only after native legal credit.

## Frozen comparison

Both receivers begin from the mounted TT90 carry and run the same twelve independent practice launches, in alternating processing order. Practice includes normal successes and failures. Each receiver can add normal actual scored motions during its own point and receives the same allowance of one separately sampled correction of an attained error per point. These practice-only native queries begin at the body actually reached after the early commitment. A corrected sample must reproduce the same incoming ball, land legally, elicit an actual far reply, have no sampled penetration, and retain its physical events when recollected via RGB and encoders. Windows from one release cannot by themselves unlock a replay proposal. The learned motion occupies an existing search slot and is reassessed in the same independent camera/encoder-initialized model. An old late sequence is never automatically issued after switching preparation.

After training, a blind physical neutral scout roster supplies up to six low and six routine offers, including at least two distinct routine wing releases. The footprint is measured from actual joint encoders, not the commanded target. At least two distinct paid practice releases must cover each difficulty band from the attained fold to open held. The held test freezes equal-sized paid motor memories and compares ordinary plus ordinary memory, folded plus ordinary memory, and folded plus its own matching memory. Only an exact newly answered hard gain over both controls, no lost ordinary routine answer, and complete matching CAD checks qualify for eight whole unfiltered games. The scout difficulty label and exact far contact/bounce are evaluator-only. [Frozen protocol](protocol.json)

The neutral scout found all 12 assigned offers on its first 18 native launches. Two ordinary offers are at the prespecified wing threshold. This fixes the physical first offers before the practice cohorts play either policy. [Neutral draw and exact incoming receipts](scout.json)

A mode router is intentionally out of scope until both individual receivers have shown complementary physical use. A routing test would separately compare fair fixed and random options with a feasibility readout learned from paired outcomes rather than simply predicting the ball.

## The fold was reached and learned, but did not qualify on hard balls

Both 12-point practice courses are complete. Under the common four-return practice cap the folded receiver made **33** real returns versus **30** ordinary. Eleven starts delivered identical first far contacts and near bounces across the receivers. The apparent game gain is not a direct rescue. The two receivers change the opponent’s later offered balls on the same independent random stream.

At the shared optical phase the median encoder elbow was −1.602 rad in the folded receiver and −1.272 rad in ordinary. The folded receiver held the distinct encoder region on 33 approaches and the ordinary receiver never did. Each receiver acquired about 130 paid recent-reference windows and selected physically observed exact memory proposals in actual play (four folded, six ordinary). A folded ordinary score was verified on seven development releases with the sustained preparation. The alternate landed one of four measured projected-low offers below 1.005 m. The ordinary path landed two of five from its own ensuing rally distributions. These unequal later opportunities are not comparative rates on identical balls. On the exact common low opening 2977, both pupils returned the 0.9854 m offer.

The pupils both missed the exact 1.0014 m opening on 4875. An independent practice-only teacher legally returned and drew an answer from ordinary's already attained body at 69.71 mm blade radius, with no sampled CAD penetration. No scored correction from the folded body was found in its 284 candidate allowance. At those nearby optical forks the ordinary and folded elbow angles were −1.246 versus −1.601 rad and measured elbow rates were +0.655 versus −0.008 rad/s. On the three folded low misses the elbow had nearly stopped. The four original physical anchors had still been folding around the relevant early optical phase, at −0.26 to −2.76 rad/s. That is a concrete motion-phase hypothesis, not a causal separation of angle from velocity in this study.

The fold had just one distinct paid low release rather than the two required to open held. The 12 matched control offers remain unplayed, and a full-game or mode-switching comparison did not start. [Complete practice tapes](practice.json.gz) · [Referee and preparation totals](summary.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt114_coupled_receiver plan
python -m scripts.experimental.tt114_coupled_receiver practice
python -m scripts.experimental.tt114_coupled_receiver scout
python -m scripts.experimental.tt114_coupled_receiver held
python -m scripts.experimental.tt114_coupled_receiver games
python -m scripts.experimental.tt114_coupled_receiver report
python -m pytest -q tests/test_tt114_coupled_receiver.py
```
