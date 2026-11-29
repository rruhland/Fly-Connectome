# Contact-first motor practice on the canted SO-101

Can the learner get denser physical instruction by varying the incoming ball around a moving paddle, rather than only searching through movements for a fixed incoming ball? This study uses the already qualified canted installation. All arm and ball evidence is from the native MuJoCo simulation, not physical hardware.

Each of 12 distinct, preassigned cases starts from a camera-controlled joint posture, velocity and command reference that the canted student actually reached in the TT90 practice course. The teacher plays eight full native movement variations around the already earned motion. It samples earlier and later points on the attained blade and six radial patch positions, then back-integrates a potential incoming practice ball. The ball must fit measured inbound velocity and spin neighborhoods and plausibly originate from an earlier near-court bounce. This is a synthesized **post-bounce teaching arc**, not an independently replayed far-side delivery, and none of its contacts count as game returns.

The control sees the same initial robot state, the same arcs, the same eight movements and the same trial budget. It shuffles motion–arc pairing by four slots. Nominal and both predetermined jitter rollouts use native collision, joint limits and downstream flight. The best four stable examples per context and arm are separately reissued in the guarded arena next to actual rendered camera frames. Only genuinely scored and CAD-clear practice tapes supply labels. The direct inverse retrieves from those causal RGB tracks, joint angles, command references and encoder-difference rates. A donor's acquired contact clock is retimed to the closest estimated encounter in the new cue. It has no access to the real ball state, the hidden coach or the evaluation tape. [Preassigned source cases, held cases and budget](protocol.json) · [Physical practice and issued camera labels](practice.json.gz)

| Practice-only count | Aligned | Shuffled |
|---|---:|---:|
| Plausible incoming arcs | 319 | 319 |
| Native hypothetical trials including jitters | 957 | 957 |
| Native nominal contacts | 319 | 305 |
| Native nominal legal departures | 148 | 145 |
| Legal nominal and both jitter variants | 138 | 117 |
| Guarded native camera replays that earned a legal departure | 48 | 44 |
| Causal camera and encoder label clocks | 189 | 170 |

The contact-first pairing increased the number of stable practice examples by 21 under equal rollout budgets. The original 48 and 44 reissued commands each earned a legal native return, with zero penetrations among 68,568 checked solver states. The higher training yield is not a claim about unseen balls or complete points. [Fitted direct motion bank](inverse.npz)

## Unchanged incoming balls

| Release-disjoint matched forks | Existing actor | Aligned learner | Shuffled learner |
|---|---:|---:|---:|
| Previously untouched misses | 0/4 | 0/4 | 0/4 |
| Previously touched misses | 0/4 | 0/4 | 0/4 |
| Previously scored controls | 4/4 | 4/4 | 4/4 |

Neither learner issued a correction. Both supplied 16 candidates over three of the eight missed offers. Rescoring the same candidates with the exact private native state found ten predicted touches and zero legal departures in each arm. Replaying six rejected candidates per arm in the actual guarded venue yielded two and three touches, respectively, but no legal return. All four scored controls retained their original joint commands and events, including the 0.986 m low ball on release 12116. All 10,698 guarded held solver states were clear.

The contact-first lesson generated more useful **practice** data, but the readout did not support the held receiving motions. Removing the optical state error alone did not rescue any of its proposals. The study did not advance to whole points because there was no held rescue to test. [Exact matched prefixes, interventions and diagnostics](held.json.gz) · [Consolidated practice and held counts](summary.json)

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt108_contact_first practice
python -m scripts.experimental.tt108_contact_first fit
python -m scripts.experimental.tt108_contact_first held
python -m scripts.experimental.tt108_contact_first summary
python -m pytest -q tests/test_tt108_contact_first.py
```
