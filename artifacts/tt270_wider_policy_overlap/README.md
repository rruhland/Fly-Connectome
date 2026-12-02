# TT270 · Do intact learned players cover different wider misses?

Compare the two full frozen TT260 learners on the **same 12 measured starts and entire opponent streams** previously used for TT264. The primary comparator is the archived TT264 entry policy, with its carried policy kept as a secondary reference. TT270 does not train new policies, mask either learned lookup, touch its body fixture, or prescribe a live ball at the simulator boundary.

Neither TT260 policy trained on any of the twelve exact measured release fingerprints. The check follows nine linked motor acquisition stages and excludes the initial motor banks, known teacher rosters and associated regulation trials. The panels and opponent calibration were already observed by the research project. This is a paired overlap screen, not a globally unseen wider benchmark or an assessment of new learning.

The fixed TT263 law may choose another sampled target if its first sector is not physically feasible, but commits before impact. It is not unrestricted full-table play. Every real natural result stays in the whole-game denominators. Native flight replay records realized timing-supported sectors and reports contact before any established patch separately. Opponent requests or selected aims cannot substitute for an observed incoming trajectory.

An exact common offer requires the same measured release, delivery ordinal, full physical far contact, actual legal near bounce, and receive-line record. An answer on an unmatched later ball is not an exact rescue. A useful complementary result would require different exclusive rescuers on opposite actual wings, on separate releases, with real subsequent replies. A union of successful policies on exact shared balls is an upper bound, not the observed performance of a routing policy. [Sealed comparison and acceptance rule](protocol.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
nice -n 8 python -m scripts.experimental.tt270_wider_policy_overlap age0
nice -n 8 python -m scripts.experimental.tt270_wider_policy_overlap age216
nice -n 8 python -m scripts.experimental.tt270_wider_policy_overlap age0-native
nice -n 8 python -m scripts.experimental.tt270_wider_policy_overlap age216-native
python -m scripts.experimental.tt270_wider_policy_overlap report
python -m pytest -q tests/test_tt270_wider_policy_overlap.py
```
