# Can one real short-game lesson supply a matched held first return?

TT180 compared ordinary frozen control before and after 48 real
continued-learning points. Two previously unseen first offers were
physically the same in both arms and changed from a miss to a paid
return. This diagnostic uses both cases, 2789 and 10848. It does not
use the separate 49-return point whose later deliveries diverged.
[Original matched physical witnesses](../tt180_retained_rally_skill/held-rescues.json)

The donor population is fixed independently of these target outcomes.
It contains all wholly retained paid groups in the actual 48-game
source, split into 1–4 paid returns in a point and at least 5. The
oldest possibly clipped tag is omitted. Then, in a *postselected
mechanism diagnostic*, the original ordinary actors reproduce the
two native first offers through the actual terminal event or the
opponent landing its physical reply. A read-only search observer
identifies the actual parents of issued motion choices. It does not
change the controls, and it checks the archived command and referee
prefixes for exact equality.

Only 10848 used a short-game donor in the affected chosen lineage.
At tick 68, the actor used `live,432,1`, the first paid group from
release 9295, a separate three-return point. 2789 chose groups from
six- and five-return points, respectively, at ticks 72 and 77. The
absence of a short donor leaves 2789 in the denominator without a
counterfactual action run. It is not a positive result for rapid
short-game credit.
[Locked donor population](protocol.json) · [Both verified issued-choice lineages](ancestry.json.gz)

The actual physical follow-up keeps the starting pre48 bank fixed
apart from a common oldest-prefix eviction. It adds the traced short
group, a whole long-game group with the same number of fragments and
rally phase, or nothing. All arms use the same ordinary planner. Only
a same-ball physical legal return and legal opponent answer in the
short arm, with both controls missing, can open the separately assigned
unfiltered independent course.

## One four-fragment lesson was sufficient

On the identical first arrival of 10848, adding the four short-game
fragments changed the first motor command at tick 68. The first paid
stroke, its actual physical contact, and the commands through the later
opponent reply were reproduced from the full post48 learner. The first
different command relative to that learner was tick 156, at the reply.
The short lesson scored and the opponent's legal answer actually bounced
on the learner's side.

The long control added the same number of first-return fragments from
release 3253, a five-return game just six points later. It reproduced
stock's miss, as did eviction alone. The successful stroke contacted
slightly farther out than both controls (75.5 versus 72.5 mm from
blade center). Its departure had higher upward velocity (3.030 versus
2.444 m/s). Independent full CAD reproduced the winning tape from
launch through the legal reply, with zero penetrations over 1,256
solver samples.

The recovery is one of the two historical failures, not a two-case
estimate of short-game training efficacy. The motion was learned on a
different release. It could be recovered from the later bank because
the diagnostic deliberately examined the successful trace.
[Exact physical branches](first-offer.json.gz) · [Frozen controls and fresh deck](branches.protocol.json) · [Full-CAD replay](short-cad.json)

![Flight after the two real paddle contacts](matched-departures.png)

Both traces start at the measured contact and finish at the first table bounce. Replaying the issued joint commands reproduced the original referee events. The four learned fragments changed the outgoing arc enough to clear the net.

## The single lesson did not change any independent game

On the six separately assigned, release-disjoint normal games, stock,
the short addition, and the equal long addition all scored
`[6, 5, 0, 1, 3, 12]`, 27 returns each. Each modified bank issued
exactly the same commands and got exactly the same referee events as
stock in all six. This includes 27 shared scored arrivals and five
shared misses. The finite lesson is sufficient for the matched 10848
rescue, but did not supply a new decision in these other normal
games. A broadly useful way to acquire and recruit such lessons
remains untested by this narrow proof.
[All independent game tapes](disjoint.json.gz) · [Two-case mechanism and six-game report](report.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt192_fast_credit seal
python -m scripts.experimental.tt192_fast_credit trace
python -m scripts.experimental.tt192_fast_credit mechanism
python -m scripts.experimental.tt192_fast_credit held
python -m scripts.experimental.tt192_fast_credit report
```
