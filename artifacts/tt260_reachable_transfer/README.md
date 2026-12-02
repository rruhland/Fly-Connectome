# TT260 · Forward transfer into physically supported stock-arm play

Do the same learner's 216 additional real bounded games improve typical play on a different, mechanically checked shot distribution? This comparison freezes both exact training endpoints, including their actual movement-reuse priority tables. It is not TT257's training of a different ordinary learner under TT256, and there are no new motor or lookup writes here.

The test uses the corrected TT256 atlas and its independently verified stationary qualification. Its requested range is a historically played positive stock blade region, not full tabletop coverage or the full stock body's workspace. Every reply is a new independent continuous request, made on an actual opponent reception. Physical paths and faults count even when the request does not yield a legal shot.

- **Age 0** is the attained TT198 reuse-trained entrant to TT216, with its original 61 confirmed reuse outcomes and frozen motor bank.
- **Age 216** is that same learner after an additional 216 bounded TT37 games, with its last 256 confirmed reuse outcomes and final frozen bank. The archived chronological outcome table is independently reconstructed from the course receipts.
- **Twelve paired starts** were sealed before either player launched. Exact measured position, velocity and spin fingerprints were excluded from both linked training histories, the prior teaching and initial motor banks, the TT256 atlas and qualification, and the named related held panels. Thirteen normal-opening measurements survived the fixed filters. One predetermined permutation selected twelve without inspecting prospective performance. The independent opening and reply seeds are matched only across the two ages.

No changes were made to camera measurements, actuators, policy selection, bank capacity or the corrected far player. Both ages run the same controller that had been used for the original TT216 held assessments. Later actual shots can diverge when the arm changes its own successful stroke. Exact matched actual incoming balls and full-game survival are different measurements. [Prospective protocol](protocol.json)

## Reproduction

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
nice -n 8 python -m scripts.experimental.tt260_reachable_transfer age0
nice -n 8 python -m scripts.experimental.tt260_reachable_transfer age216
python -m scripts.experimental.tt260_reachable_transfer report
nice -n 8 python -m scripts.experimental.tt260_reachable_transfer verify
python -m pytest -q tests/test_tt260_reachable_transfer.py
```
