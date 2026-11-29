# TT175 protects stock play while comparing continuous motor proposals

TT173 reduced release-held precontact joint-reference error with a wider library, but prioritizing paid movements did not beat learning movement structure from both paid and missed episodes. TT175 tests the release-held blind composition against stock search and nearest paid retrieval. It does not treat the offline movement metric as a reward or a controller result.

The eight matched historical branches use the original stock body, ordinary optical observer, standard joint commands and limits, the same carried point-start motor memory, and the same continuously random reactive opponent. There are six originally touched but unscored off-center receptions, plus two separate paid routine controls. All eight releases were held out of the TT173 motor chunk fit. These are actual physics forks, not a fresh full-game roster. The archived offer index isolates the fork for measurement and is not a learned task cue. No impact truth or future image enters option generation.

The three actors each retain the original 28 primary and, when already called for, 12 fallback short candidates. The experimental actors can exchange up to three fallback slots for bounded joint programs, only after the unchanged primary shortlist has no nominal legal result and has plausible contact. A currently leased robust stock movement is protected. The original limited long and uncertainty checks are used, and newly composed/retrieved moves cannot displace the incumbent on zero perturbed legal agreement. Search capacity is identical at the corresponding decision. The number of actual finalist rollouts can vary with the candidates that qualify, and later branch workloads can change only after a real consequence. Retrieval selects paid nearby moves from the same training pool, while the composition is blind to all reward labels in that pool.

The preflight found at least one bounded new reference path in each of the six assigned misses, separated from all three nearest paid paths by 68–105 mrad RMS on the first 9–16 controller ticks. This measures distinct executable references, not attained native motion or legal return. The physical run has a second novelty screen against the entire actual native fallback and separately records when distinct actuator commands were issued. The local composition uses a small neighbor query and local ridge solves, no backprop. New public trajectories could be appended to the library without collecting a new game-scale dataset, but TT175 freezes both candidate libraries to keep the physical comparison independent. Standard paid motor-memory updates remain enabled in all arms.

## Reproduction

Use the repository's pinned native environment from the original checkout. The existing registered artifacts should be used for reproduction, rather than re-registering after opening outcomes.

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt175_protected_chunks preflight
python -m scripts.experimental.tt175_protected_chunks run --limit 3
python -m scripts.experimental.tt175_protected_chunks run --limit 8
python -m scripts.experimental.tt175_chunk_report
python -m scripts.experimental.tt175_chunk_report --replay
```
