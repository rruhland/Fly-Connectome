# Does an easier virtual contact lead to a regulation return?

TT124 tests a specific contact-search failure on the centered SO-101. If a near miss is close to a playable stroke, starting in a model with a larger paddle face might expose an outgoing trajectory that can be retained while the paddle shrinks. The diagnostic uses the existing camera/encoder-initialized native model, with the same measured releases, joint limits and continuous reactive TT37 opponent in the independent regulation arena. It never changes the actual racket, ball, fixture or opponent.

Eleven archived arrivals were assigned before any new trial. Three are known difficult cases from TT83/TT118. Six are distinct terminal losses from the later TT111 live course, each with zero historical nominal legal candidates at its assigned decision. The two remaining arrivals are previously scored routine controls. The archived commands replay the acquired body and the regulation opponent up to that decision. The actor sees only the reconstructed camera and encoder history. Neither release ID, archived future commands, nor exact private native state selects a new candidate. Control and treatment are paired on the same observation. The original saved point and its suffix control are evaluator evidence only. [Frozen arrivals, prospective game schedule and source hashes](protocol.json)

The two policies use 140 native direct-joint trajectory candidates and 27 final regulation candidate evaluations for each unprotected search. The first two candidate sets are bit-identical by hash. Both reuse several direct trajectories, perturb mixtures of earned joint/time modes, and test a small joint change targeting the interior of the blade while holding its normal and plane locally fixed. There is no learned gradient. The control assigns all search labels using the ordinary 76 mm cylinder and keeps the results of all five rounds. The curriculum assigns labels at 76, 102, 89, 82 and 76 mm and retains only regulation-model labels for the final shortlist. Each widened radius lives in a private clone that updates the collision bounds but preserves all body masses, inertias, motor parameters and the material/contact law. A controlled MuJoCo check witnesses a 91 mm radial ball placement contacting the enlarged blade alone.

An already supported ordinary regulation decision is protected. Otherwise a proposal must be a legal anticipated return under the unmodified nominal model and one or both prescribed camera-error settings. At most one candidate per condition can be issued on the original offered ball in an isolated assessment fork under full native CAD guard. A virtual contact or virtual landing never counts as an earned return or updates the online learner. Picking a proposed action does not consult subsequent real ball evolution. The full-game advancement criteria were two independently verified new curriculum returns answered by TT37, including at least one that the equal-budget control could not rescue, and no loss of a routine return. This is a fork-stage experiment, not a reported unbroken rally.

## What changed on identical offers

| Metric | Regulation only | Widen, then shrink |
|---|---:|---:|
| Unprotected archived misses searched | 9 | 9 |
| Native candidate evaluations, including final votes | 1,503 | 1,503 |
| Native control frames across the five search rounds | 37,704 | 38,982 |
| Modeled separations across the five search rounds | 551 | 646 |
| Modeled separations beyond original radius | 0 | 297 |
| Legal regulation-model trajectories in the final round | 32 | 40 |
| Actual matched misses rescued and answered | 1 | 1 |
| Prior scored offers retained | 2/2 | 2/2 |

The larger blade found more touches, but it did **not** rescue a new release beyond regulation search. Seven missed arrivals produced no legal proposal in either arm at any radius. On 8544, the curriculum had 27 final nominal legal paths versus 22 for the regulation control, but neither passed a single jitter vote. Both routine returns were retained by the ordinary supported-plan gate, which does not test replacement of a vulnerable routine shot. [Search ancestry, simulated candidates and actual issued fork tapes](forks.json.gz)

On 14347 both searches earned the second near-side return after the archived controller sent the same ball into its own half. TT37 returned both changes. The selected physical contacts were 71.57 mm and 68.98 mm out from the blade center, respectively. The chosen curriculum motion descended from a path already rated legal in the common first regulation round. The result shows two plausible direct joint paths and a slightly less peripheral contact, not a curriculum-specific bridge from no solution. A separate replay of the stock and both corrected tapes matched all original contact and referee events through the claimed outcomes, using 732 controls and 5,851 CAD checks with zero penetrations. None of the three proved tapes was counted as a prolonged unbroken rally. [Independent original-geometry replay](replay.json)

The curriculum did not meet its sealed whole-game gate. Equal-budget means equal candidate count here, not identical solver work. The results rule against promoting this schedule on the tested offers. They do not rule out changes to earlier preparation or a better contact estimate.

The positive regulation-only control was taken forward separately. It improved the initial six-point aggregate from 33 to 52 with one identical-offer rescue, one large loss on a changed trajectory, and a search cost too high for a synchronous 60 Hz controller. [Prospective whole-point follow-up](regulation.md)

## Reproduction

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt124_contact_curriculum seal
python -m scripts.experimental.tt124_contact_curriculum forks
python -m scripts.experimental.tt124_contact_verify
python -m pytest -q tests/test_tt124_contact_curriculum.py
```
