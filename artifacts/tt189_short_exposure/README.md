# Short practice at the same number of completed receives

This compares two ways to spend a fixed amount of real practice. The ordinary course let every point run to a physical end. The capped course keeps the original learner, its learned starting bank, the regulation dynamics, and each independent broad TT37 target draw. It deliberately ends a drill just after the third genuine arm return, or fewer if that completes the matched receive budget. It never cuts an incoming ball in flight or creates a false terminal loss. These capped drills are not long-rally records. [Sealed roster, doses, and input hashes](protocol.json)

| Historical whole training points | Completed receives | Paid arm returns | Completed misses |
|---|---:|---:|---:|
| 12 | 70 | 58 | 12 |
| 48 | 294 | 247 | 47 |

A completed receive is a physically delivered ball with a legal near-side bounce, followed by the actual return result. A point that reaches a cap exits immediately after the last real own landing, following ordinary motor credit. If it comes to a native premature end instead, the already completed bona fide receive outcomes count and their unused budget carries forward. Points with no legal delivery stay in the record and contribute zero attempts. The dose can only be reached by actual play. Natural ends without a legal delivery and deliberate post-return stops are tabulated separately.

The first 48 drills use the original assigned release recordings, order, and random streams. Any further drills use preassigned shuffled passes over those same 48 recordings with unrestricted, freshly seeded continuous goals. The launcher and active player restart a real point between drills, but all earned motion fragments and the serial after each played point are carried. Training uses the ordinary historical player. Identical common-bank initial drills are checked against the signed controls and the native event prefixes in the original historical control.

Three diagnostic starts during harness setup were not used for credit or counted toward either dose. The archived ordinary setup replay matched all 297 physical control steps, native events, and the memory digest exactly. The final cap test counts the last actual own legal landing even if a passive separation from the table is logged later in that same control tick. It rejects any actual new far contact or live inbound at the cap. [Separate setup accounting](setup-audit.json)

The exact bank at 70 completed receives is assessed without further learning on all 24 familiar TT157 exam releases. The exact bank at 294 is assessed in the same way on the 32 independent TT180 exam releases. Both exams are disjoint from the practice release IDs and their measured launch states, and from each other. They run as full standard point evaluations, not practice-length drills. The unchanged before and matched-dose whole training controls are reused. Exposure counts are matched, but short practice necessarily spends more of them on early receive phases and restarts, and the two learners can generate different later incoming balls. Coverage and paid versus missed exposure separate these effects. No evaluation outcomes select a training release or adjust the cap.

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt189_short_exposure seal
nice -n 3 python -m scripts.experimental.tt189_short_exposure train70
nice -n 3 python -m scripts.experimental.tt189_short_exposure exam70
python -m scripts.experimental.tt189_short_exposure early-report
nice -n 3 python -m scripts.experimental.tt189_short_exposure train294
nice -n 3 python -m scripts.experimental.tt189_short_exposure exam294
python -m scripts.experimental.tt189_short_exposure report
nice -n 3 python -m scripts.experimental.tt189_short_exposure verify
```
