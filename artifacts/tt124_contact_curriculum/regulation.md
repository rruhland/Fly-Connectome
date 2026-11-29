# The regulation-only search in ordinary play

The widened-contact method retained no unique physical rescue. The matched regulation-only control nevertheless scored the same archived miss on 14347. This follow-up tests that simpler search without opening the curriculum's advancement gate. It ran the original centered SO-101 and the unchanged, continuously randomized reactive TT37 partner in native MuJoCo on six new, outcome-blind measured starts. The releases were drawn from 108 eligible recordings outside both the established training and diagnostic sources and the entire assigned TT111 stream. All starts count. [Independent prospective schedule](regulation.protocol.json)

Both actors begin from the same actual TT107 motor memory and update it after genuine legal near-side returns. The added search only runs on inbound public observations without a perturbation-supported original decision, at most twice per approach. All its samples are in the original camera-/encoder-initialized twin. A proposed replacement still requires a nominal legal trajectory and a legal result under at least one of the two prescribed optical error settings. It issues direct motor references subject to the ordinary slew, torque and clearance constraints. No virtual blade or past game tape contributes a control decision. Between games each arm preserves only its own learned state from the completed preceding point.

A matched outcome is defined before comparing score. Both the revealed physical far-side strike and the first bounce on the near side must match. The outgoing parts of the two games may then diverge even if both return that offer. A changed rally total alone is not attributed to a rescued offer.

## Six whole points

| Measured release | Stock own returns | Regulation-only own returns |
|---|---:|---:|
| 5530 | 1 | 3 |
| 6388 | 11 | 32 |
| 15242 | 2 | 3 |
| 10848 | 1 | 8 |
| 7546 | 0 | 0 |
| 12403 | 18 | 6 |
| **Total** | **33** | **52** |

The regulation search improved four points, tied one, and shortened one. Median own returns rose from 1.5 to 4.5. All 12 points reached the ordinary native referee. The two arms received 14 identical physical offers. The original arm sent the second ball on 5530 into its own half. The expanded search returned that identical 1.042 m projected-height arrival, and TT37 answered it. The regulation arm lost none of the identical offers that stock returned. The first changed control on 6388 was at tick 469, when the added search took over from a weak stock choice on the same offer. Both arms returned that ball and the rest of the trajectories diverged. Neither 10848 nor 12403 can isolate the effect of a new search window, since their first changed commands came before the first added selection on that point after prior active learning had already differed. [Paired normal point actions and referee events](regulation.games.json.gz)

Stock used 92.55 CPU seconds for 3,797 controls and 33 earned returns. The expanded arm used 155.80 CPU seconds for 5,614 controls and 52 returns. That is 24.38 versus 27.75 ms per control, and 2.80 versus 3.00 CPU seconds per earned return, including the extra physical play. The 19 added weak windows used 19.54 CPU seconds in total, averaging 1.03 seconds per window, and nine issued a supported path. This is a pilot with a clear same-offer rescue and a large negative pair as well as large gains. The 32-return game is shorter than the established 67-return record.

The five action-divergent pairs independently replayed in the unmodified native court through referee termination. All events and placements matched, with 9,235 issued control ticks, 73,835 original CAD samples, zero penetrations and a minimum signed clearance of 10.23 mm. The sixth pair shared identical control and referee tapes. [Independent full replay receipt](regulation.replay.json)

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt124_regulation_games seal --feeds /tmp/tt25-rallies.json
python -m scripts.experimental.tt124_regulation_games run --feeds /tmp/tt25-rallies.json
python -m scripts.experimental.tt124_regulation_games verify
python -m pytest -q tests/test_tt124_regulation_games.py
```

## Longer matched course

Before reading the remaining pilot outcomes, the continuation locked TT111 assignments 121–192 in their original order and the byte-matched live checkpoint from exactly 120 ordinary points. Its real carried serial is 321, including earlier practice. The ordinary arm is the already assigned chronological TT111 stream. The new arm independently carries its genuine returns forward from that exact memory. Release 6765 overlaps the earlier TT124 diagnostic roster. It remains in the whole comparison and is excluded from the 71-release subgroup untouched by TT124 diagnostics. The stricter 70-release comparison also leaves out 7812, a release represented in the older motion basis. The gate required more pooled legal returns, at least one identical-offer rescue, and no more identical-offer losses than rescues on all six pilot pairs. The pilot met that gate. [Locked season and advancement rules](sustain.protocol.json)

All 72 pairs finished. The expanded arm made **366 own returns versus 325** for ordinary TT111, with far-side totals of 434 and 393. The median was two in both arms. The expanded arm improved 14 points, tied 37 and shortened 21, including 25 zero-return points versus 24. Its longest run was 34 on two assignments, versus 29 for ordinary TT111. No point exceeded 67. Removing only the TT124 overlap leaves 366 versus 325. Removing the old motion-basis overlap as well leaves 359 versus 323. [Paired season totals and per-point contrasts](sustain.summary.json)

The 108 identical offers gave **zero rescues and one loss**. On assignment 179, release 7644, stock returned the first ball and completed a two-return point. The expanded-learning arm touched the identical first ball but the ball went to the floor. The first changed command was at tick 68, before its only extra search at tick 72. That search found no legal candidate, so it issued nothing on the missed offer. The two arms had already acquired different memories. This is a regression under carried learning, not a failed new action selected in that window. The additional aggregate returns came from points that went down different outgoing and reply trajectories. [Full live added-arm commands, search decisions and referee events](sustain.live.json.gz)

Ordinary used 917.18 CPU seconds over 38,113 controls, versus 1,103.04 seconds over 41,941 controls. Including play, that is 24.06 versus 26.30 ms per control and 2.82 versus 3.01 CPU seconds per earned near return. The 146 extra windows cost 96.79 CPU seconds, or 0.663 seconds per window. Eighteen selected a path. Fifteen earned strokes had a selected extra action at some point in their approach. The final 768-slot bank retained 27 fragments from six of those strokes, although a later ordinary decision may have superseded an earlier selection. The portable bank contains only fragments from issued movements on genuine legal returns, not any of the modeled targets. [Final serial, provenance, counts and portability manifest](sustain-final.json) · [Exact final motor bank](sustain-final.npz)

```sh
python -m scripts.experimental.tt124_regulation_season seal --feeds /tmp/tt25-rallies.json
python -m scripts.experimental.tt124_regulation_season run --feeds /tmp/tt25-rallies.json
python -m scripts.experimental.tt124_regulation_season report
python -m scripts.experimental.tt124_regulation_season export
```

The extra search is too costly to run synchronously at 60 Hz. The export records only the motor memory earned from actual returns, not the searching actor or its simulated candidates. An identical ordinary actor with learning and expansion off can then use that bank on the already fixed TT123 24-release deck, beside the ordinary final TT111 bank. None of those measured releases enters the 192-point training stream. Four overlap the separate TT124 pilot or diagnostic forks (positions 4, 7, 9 and 12), which stay in the intent-to-test score and are separately withheld from a 20-release diagnostic-disjoint summary.
