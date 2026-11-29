# Try a previously paid movement after a real miss

The stock learner made no return on repeated versions of opening 7776,
even while its private short-horizon model consistently reported a
solution. An independent learner, after 20 other ordinary games, paid
on the same opening and reached eleven. Neither that winning motion
nor its learned motor checkpoint is a donor here.
[Earlier learning and exact 7776 tapes](../tt111_fresh_continuation/README.md)

Previous early camera-error adaptation and signed perturbation mostly
failed to beat equal controls. Switching memory books under the same
forward screen did not improve the game consistently. The 7776 and
6500 cases remained misses even when a nominally reliable alternate
path was carried through real impact. This experiment takes one
actually paid direct plan from a different release and executes it
under ordinary limits without requiring nominal acceptance.
[Camera-error learning](../tt45_errors/README.md) · [Signed probes](../tt53_signed_practice/README.md) · [Memory switching](../tt66_memory_choice/README.md) · [Nominal exploration and commitment](../tt129_failed_context/README.md)

The three books contain joint reference paths from earlier paid plays.
They cover the foundation demonstrations, a prior season, and the
last continuation before the later 7776 learning witness. Donors from
every tested release are excluded. While the actor receives a ball,
RGB-derived position and velocity, the joint encoders, and the recent
commanded references identify a plausible movement in each book. The
path is aligned to the current joint references for the first seven
controls, held through its approach unless visible flight reverses,
and clipped by the original direct controller. Plan candidates do not
receive a contact time, release identity, private ball, or opponent
target. Only actual referee feedback marks the selected option as
paid or missed. The nominal search continues underneath and never
accepts or rejects a trial option.

Each learner starts from the same five common observation points.
There is one known routine control alongside the four old touchable
misses. Only a close match to a common real miss enables a probe.
The ordinary actor, outcome-blind schedule, and feedback learner all
continue updating their usual motor memories on paid returns. The
two probing arms get one option per eligible trial. The schedule
cycles the same three options without using its outcomes. The
feedback policy avoids tried failures when possible and reuses an
option that actually paid. A matched repeat keeps the first legal
offer fixed and independently draws the subsequent requests. The cap
is five learner returns. These are short practice points, not max-rally
qualification. The protocol requires at least two same-arrival feedback
rescues before unlocking the preassigned independent first draws.
[Frozen sources, order, and draws](protocol.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt135_paid_exploration seal
python -m scripts.experimental.tt135_paid_exploration practice
python -m scripts.experimental.tt135_paid_exploration redraw
python -m scripts.experimental.tt135_exploration_report
python -m pytest -q tests/test_tt135_paid_exploration.py
```
