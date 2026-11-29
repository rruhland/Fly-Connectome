# Explore achieved stock-arm movements before the low ball arrives

TT163 spread already-available proposal roots at one ordinary decision. TT186 optimized late trajectories on a chosen physical contact objective. TT201 tested single-joint recovery. This is instead a small offline repertoire teacher that mutates coordinated smooth five-joint rates starting just after the first real far-racket separation. It preserves the best attained trajectory in each region of early native behavior. Cells use blade center position at two fixed precontact clocks, its lateral displacement between those clocks, and its attained face heading. Those descriptors are calculated from the *achieved* stock encoders, not requested motor targets or return labels. The compare arm breeds the 48 globally best distinct executed trajectories and has the same maximum parent capacity, exact starting 32 candidates, perturbations, native simulator, outcome quality objective, 224-trial budget and one real finalist attempt. [Frozen method and actual source balls](protocol.json) · [TT163](../tt163_reachable_retrieval/README.md) · [TT186](../tt186_inverse_teacher/README.md) · [TT201](../tt201_outbound_stop/README.md)

The mandatory routine case is first. The fixed natural lows are an actually unreturned center arrival on 3821 and a separate wing miss on 4790. The same previous real measured launch and every unchanged random opponent goal remains in the world. The near body and ball are exactly reached by the ordinary issued prefix, not teleported in the real continuation. Only the private practice evaluator receives the current native state. No stock actor or finished-game policy uses it. A single valid new actual low must be legal, clean, and physically answered by the far player to count. Native fitness is not pay and none of these diagnostic continuations is a full new game.

## Result

The achieved-motion archive explored more cells on all three arrivals, but **neither method paid or answered either low**. The routine trial passed. Both methods chose the same successful new joint tape out of their common initial population and the genuine far player answered it. The tape contacted at 32.4 mm from the blade center and departed at 4.98 m/s. That qualifies the evaluator on an ordinary stroke, but is not evidence in favor of either search.

| Unchanged source arrival | Achieved cells, global / repertoire | Private touches, global / repertoire | Private legal, global / repertoire | Actual paid and answered, global / repertoire |
| --- | ---: | ---: | ---: | --- |
| 13509 routine | 166 / 175 | 48 / 30 | 9 / 6 | Yes / Yes, same tape |
| 3821 low center, 0.994 m | 164 / 175 | 11 / 6 | 0 / 0 | No / No |
| 4790 low wing, 0.963 m | 179 / 190 | 10 / 3 | 0 / 0 | No / No |

On the low center, even the most interior of the native candidate touches was 68.7 mm from blade center, and every one continued toward the learner. Both actual finalists missed altogether. On the low wing, the repertoire found and reproduced a genuinely different forward/upward graze, but its 75.0 mm radius and near-edge-on face alignment of 0.039 sent it to the learner's own half (front edge, y = −26.2 mm), not a legal return. No low candidate in either search combined forward/upward departure with contact inside 45 mm. More spread in the early movement descriptors did not uncover useful contact geometry on these arrivals. This rules against this bounded smooth stock-tape perturbation repertoire, not against stock-arm reachability or all quality-diversity methods.

All three ordinary continuations matched their recorded event prefixes exactly. All six labeled final branches matched the original far hit, near bounce and receive line. Including the deduplicated routine, the original checks and finalists cost 744 actual 60 Hz controls and 4,912 close-geometry checks with zero recorded CAD penetrations. Both methods had 224 distinct issued tapes per case within method. They share an initial batch and some later tapes, so there were 390, 395 and 403 distinct tapes across methods. The private matched searches took 10.04 process CPU seconds total (32.1 seconds entire run wall time). No example entered the ordinary learner, and no new full point or record is claimed. [Summary](summary.json) · [Complete native candidate and actual event receipts](native.json.gz)

The actionable constraint is the low interior contact, not early diversity by itself. To warrant more practice on this body, an alternative generator should first demonstrate a *different* genuinely attained centered pose with forward/upward blade velocity in the correct phase, before spending on larger cell counts or a live course.

Existing source states and native continuing games are read-only. The single nice-6, one-thread native search starts after publication of the completed TT200 actual live64 tape.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
nice -n 6 python -m scripts.experimental.tt214_achieved_repertoire seal
nice -n 6 python -u -m scripts.experimental.tt214_achieved_repertoire run
python -m pytest -q tests/test_tt214_achieved_repertoire.py
```
