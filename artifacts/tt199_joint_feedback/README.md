# TT199 episode-trained closed-loop direct joint residual

TT199 tests a compact residual on the competent frozen ordinary TT80 controller, not a new planner or replacement motion library. The published robotic table tennis system used Blackbox Gradient Sensing for short incoming-ball episodes and a temporal input of eight frames, then issued joint velocities. TT199 borrows direct temporal action and antithetic whole-episode rewards. It does not borrow hand-labelled forehand/backhand classes, a stipulated trajectory intercept, measured true ball state, or a reference style pose. [D’Ambrosio et al., §II-C](https://arxiv.org/html/2408.03906v1#S2.SS3)

TT65 selected a mixture of previously archived paths once per offer. TT185 tried to reconstruct earlier actions from teacher-forced observation sequences. TT100 updated two planner timing/exploration scalars. TT199 instead changes actual signed rates at each arriving control based on the latest public observations. Eight-clock history carries causal ordinary stereo position and velocity, own measured joint angles and short changes, past issued commands and reference-to-encoder error. A 70-weight matrix, shared across releases, creates small smoothed changes on the five positioning axes. The gripper, geometry, joint/torque/slew limits, opponent, credited memory and search remain ordinary. A currently leased robust stock plan attenuates changes to 32%, not zero. Zero parameters return the literal stock command.

Four genuine first-offer receipts span two difficult wings, previously paid low wing, and routine. Three orthogonal plus/minus perturbations use the same four natural physical states. The shared prefix is evaluated once per case on actual RGB and branched before the first allowed residual. The snapshot retains the actual active plant and opponent and the ordinary actor/eye history. Every later eligible camera frame is rendered from its own active branch, so there is no playback across divergence. Each outcome compares the same actual far impact and near bounce under the ordinary 1e−8 trace-field tolerance. Binary differences are retained. The stock counterpart has exact archived commands and events, and binary event equality is mandatory through the first changed action. An approach fault scores zero. There is no touch, separation or proximity reward. The sole utility is actual legal return plus 0.40 for the real opponent's next legal near bounce. A direction that loses ordinary routine utility cannot contribute to the gradient. A separately reserved set of four actual matched offers qualifies any frozen weights before a disjoint six-point full-law schedule can open.

The no-new-physics archive screen verified 27–32 eligible real-sensor clocks per practice release. With archive trajectories held fixed, the rate scale .35 crossed the planned sensor-authority gates (0.0211 median and 0.0115 minimum RMS normalized rate change). The first real causal test used one touched miss and one routine control. Both signs issued different precontact commands on each, and both stayed inside limits. The difficult branch moved 28 clocks at .0404/.0400 RMS while staying unscored. The routine branches paid and were answered at .0144/.0161 RMS. Neither local replay nor these scale checks establish a learned advantage.

## Actual training verdict

All 24 perturbations changed precontact commands (629 control clocks in total). Actual RMS signed-rate changes ranged from .0144 to .0409. The canonical first far contact, near bounce and target are exactly identical across all saved pairs. Eight resumed pairs differed only by in-memory list-versus-tuple representation before serialization. Every zero branch reproduced its archived standard issued command/event prefix.

| Ordinary source receive | Stock legal and answered | Six antithetic variants legal and answered | Variant touches |
| --- | ---: | ---: | ---: |
| 12116 difficult right wing | 0 | 0 | 6/6 vs stock touch |
| 15035 difficult left wing | 0 | 0 | 5/6 vs stock no touch |
| 5463 paid low wing | 1 | 6 | 6/6 |
| 6487 paid routine | 1 | 6 | 6/6 |

The true payoff differences are zero across all three directions and all four inputs. The resulting frozen weights are exactly zero. The separately declared release-disjoint short and full-course gates remain closed. This experiment established closed-loop contact control at these doses on one lost wing, not scored skill acquisition or generalization. Independent replay of the untouched control and all five newly attained interactions checked 4,466 CAD solver states without penetration. The measured new radii were 75.21–75.85 mm. Each ball still departed toward the learner (−2.21 to −2.80 m/s along y) and downward (−1.82 to −2.28 m/s along z), so proximity credit would not have been equivalent to scored progress.

Sharing only causal prefixes used 1,216 real stereo pairs for the 28 unique native branches, including the repeated prefix setup at the pilot/continuation boundary. Issuing the same branches from launch independently would require 1,866 at the same exposure cadence. This is an exact exposure-count comparison (35% fewer), not a whole-loop timing counterfactual. Actual pilot plus continuation took roughly 56.4 process CPU seconds across the registered case clocks, excluding setup outside those clocks. No renderer reuse after the branch altered perceived observations.

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt199_joint_feedback offline
nice -n 5 python -m scripts.experimental.tt199_feedback_report practice
python -m pytest -q tests/test_tt199_joint_feedback.py
```
