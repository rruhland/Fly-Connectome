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

## At 70 receives, neither practice schedule retained the starting score

The short learner reached 70 real receives across 27 drills. It earned 62 returns and 272 fragments, compared with 58 returns and 251 fragments in the 12 unrestricted games. Nineteen drills ended by design on a legal arm return. Eight ended naturally. The last drill used the smaller cap of one own return. Actual gameplay cost was 196.37 CPU seconds and 257.09 wall seconds, compared with 164.40 CPU seconds in the original games, whose elapsed wall times were not recorded. Short practice had no attempts beyond the third receive, while the full schedule delivered 39 balls after at least three own returns. [Exact early acquired bank](dose-70.npz) · [All early training, exam, and coverage metrics](early-results.json)

| Frozen 24-game TT157 exam | Own / TT37 | Zero | At least five | At least 15 | Best |
|---|---:|---:|---:|---:|---:|
| Identical starting bank | 187 / 211 | 3 | 14 | 6 | 19 |
| Full games, 70 receives | 125 / 149 | 3 | 9 | 1 | 26 |
| Short drills, 70 receives | 115 / 139 | 4 | 10 | 1 | 23 |

Relative to the equal-dose unrestricted bank, eight games lengthened, six shortened, and ten tied. Short practice produced ten fewer returns in total, with a paired mean interval from −2.83 to +1.92. Against either control, short practice lost one exactly matched incoming ball and rescued none. Its extra early paid practice did not preserve the original retained score. The 294-dose study continued as prescribed. [Early full-point tapes](exam-70.json.gz)

## At 294 receives, the short learner improved but the ordinary learner sustained longer points

Short practice improved from 115 to **171 legal arm returns** across the full 32-release independent exam. That was **54 fewer** than the 225 earned after the same number of completed receives in unrestricted training. The short learner got five returns on more releases, while the unrestricted learner got 15 or more on more releases and had the much longer upper tail. Neither trained game set changed the physical opponent or received further motor updates in this exam. [Complete independent exam](exam-294.json.gz) · [Paired results for both doses](results.json)

| Frozen 32-game TT180 exam | Own / TT37 | Zero | At least five | At least 15 | Best |
|---|---:|---:|---:|---:|---:|
| Identical starting bank | 115 / 145 | 10 | 9 | 1 | 24 |
| Full games, 294 receives | 225 / 255 | 8 | 12 | 5 | 49 |
| Short drills, 294 receives | 171 / 201 | 8 | 15 | 2 | 19 |

Short versus starting improved on 11 games, shortened five and tied 16. The two consecutive blocks gained 17 and 39 returns, and the paired mean interval was +0.344 to +3.313 returns per game. The short actor rescued two exactly matched incoming balls and lost none, at releases 2789 (0→2 whole-game own returns) and 10848 (0→4). The largest whole-point gain was 2→16 on 3286. All three paired cases independently replayed with zero penetrations in 23,356 full-CAD solver samples. Short versus unrestricted shortened 12, lengthened nine and tied 11, with no matched incoming flips. Both blocks trailed unrestricted, by 17 and 37, and the paired mean interval of the full difference spans zero (−5.469 to +1.594). Forty-five of the net 54-return deficit accumulated after the fifteenth own return. [Native replay receipts](verification.json)

| Training to 294 attempts | Real starts | Paid / missed | Credited motor rows | Own-landing stops | Controls | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| Unrestricted | 48 | 247 / 47 | 1,080 | 0 | 28,488 | 710.02 |
| Short drills | 123 | 245 / 49 | 1,079 | 71 | 31,049 | 745.06 |

The short schedule used 75 extra launches, all with new unrestricted target streams. Its 923.50 seconds of measured gameplay wall time excludes the separate exam and diagnostic starts. It had 120 first receives and no attempts after three prior returns. The full regimen had 47 first receives and 174 after three prior returns. The nearly identical count of paid movements and rows rules out a raw practice-count explanation on this course. Neither final capacity contained any of the starting rows. The 768 retained rows represented 67 reward-bearing short games versus 27 full ones, so broader episode membership did not substitute for within-rally experience. The test changes both restart frequency and the mix of physical situations and cannot isolate which part of that change mattered. [Complete capped training tape](dose-294.json.gz) · [Exact serial-516 bank](dose-294.npz)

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
