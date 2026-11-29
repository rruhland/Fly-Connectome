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

## Primary result

The four hard openings were all scoreless in the shared initial
points. The routine control reached all five. The subsequent first
balls matched physically in every policy pair.

| Policy | First arrivals paid | Points reaching two | Points reaching five | Total own paid returns |
|---|---:|---:|---:|---:|
| Stock | 3/15 | 3 | 3 | 15 |
| Outcome-blind schedule | 5/15 | 5 | 5 | 25 |
| Feedback selector | 4/15 | 4 | 3 | 18 |

The only acquired opening was 3431. The schedule paid on the second
and fourth exposures, including the common observation, and reached
five both times. Feedback chose the season-book option after three
misses, paid on exposure four, and reached three. Stock never paid.
The other three original misses, including 7776, stayed scoreless for
all arms. All three book options physically changed the 7776 commands
and contacted the ball at the rim. None made a legal landing.

Both failed and successful 3431 alternatives contacted within 75–76 mm
of blade center. The first successful candidate changed the outgoing
vertical velocity from −0.887 to +2.932 m/s. This was a better
departure from the same thin contact region, not a more centered reach.
An exact independent full-CAD replay reproduced all five learner
returns, five opponent returns and 4,088 solver samples with zero
penetrations. Five was the cap, not a natural end or an endurance claim.

The feedback selector did not beat equal outcome-blind exploration,
and one recovered release did not meet the primary transfer gate.
[All 50 actual points, commands, and referee events](practice.json.gz) · [First through fifth return and contact accounting](summary.json) · [Independent CAD witness](3431-cad.json) · [Bank immediately before the first successful probe](checkpoints/03-schedule.npz)

## Can one earned probe be recalled?

The follow-up restores the same motor bank from immediately before the
first 3431 rescue. Both selectors receive exactly the two public
state-option records from the first 3431 paid and missed probes. The
control swaps their two outcome flags. Neither receives the executed
3431 tape. All three policies still update the ordinary motor bank on
actual returns during each point.

With the first arrival held physically identical and a new stream for
later replies, the true association selected the season option and
reproduced the original physical events through the first paid landing.
It reached the cap of five again. Stock and swapped association scored
zero. That is selective reuse of one paid lesson on the same ball.

On four untouched, independently changed first draws, the arms all
scored 5, 3, 5, and 5. The learned selectors never intervened and the
full motor commands and referee events matched stock in every point.
The new public cues were 0.845–1.691 from the taught cue under a fixed
0.74 match bound. All four stock openings paid, so unlike the exact
repeat this sample contains no independent failed opening the learner
could rescue. It provides no evidence of transfer to a new hard ball.
[Frozen reward swap and changed draws](retain.protocol.json) · [All retained commands](retained.json.gz) · [Matched return counts and cue distances](retained-summary.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt135_paid_exploration seal
python -m scripts.experimental.tt135_paid_exploration practice
python -m scripts.experimental.tt135_paid_exploration redraw
python -m scripts.experimental.tt135_exploration_report
python -m scripts.experimental.tt135_retain_probe seal
python -m scripts.experimental.tt135_retain_probe audit
python -m scripts.experimental.tt135_retain_probe run
python -m pytest -q tests/test_tt135_paid_exploration.py
```
