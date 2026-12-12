# Deep returns after a shared approach

**One fixed timing and pan correction added one matched return on twelve new starts.** The corrected arm lost all nine wide replies. Stop this search. The evidence supports a small live difference on one shot and leaves the general deep return problem open.

## Live drill

[TT2193](../tt2193_live_rim/direct/protocol.json) preassigned twelve fresh complete streaks per role on the same deck, disjoint by launch and measured release from the historical practice inputs. The far paddle requested a depth change on every earned reply using TT2102, with the existing physical reach checks. TT994 handled every opening, including replacements after two unplayable feeds per role. Only legal arm awards counted. Every streak ended with an arm fault. Each role carried ordinary memory independently through all starts. The new strokes received no further updates.

The player used the public TT1781 onset depth cue after an earlier award in the point. On an estimate of at least 1.10 m, initial used the TT2163 rim stroke trained on earlier successes and touched errors. Direct used the same first eight commands then advanced the reference ramp by 0.70 control ticks and offset the mirrored pan target by −0.045 rad. Every received reply met the measured depth threshold and triggered the public cue.

| Player | Returns total | Median | Immediate failures | Deep | Wide | Low | Multiple changes | Replies by opponent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 12 | 1 | 0 | 0/12 | 0/8 | 0/7 | 0/9 | 12/12 |
| Initial | 13 | 1 | 0 | 1/13 | 0/8 | 1/8 | 1/9 | 13/13 |
| Direct | 14 | 1 | 0 | 2/14 | 0/9 | 1/8 | 1/9 | 14/14 |

[TT2194](../tt2194_rim_audit/summary.json) checked separate native witnesses for 8,052 commands and reconstructed the new movements from public inputs. First differences from initial occurred at tick eight on all twelve starts. Both new variants saved launch 4190. Direct alone saved 5468. No matched losses. The required three saves vs ordinary and two vs initial were missed by one each. On direct the misses were four whiffs, four estimated rim faults, three short and one other. One reply repeated within all five change thresholds. No later fallback indices and no consecutive multi-change pairs occurred on direct. These narrow depth drills are development data. They establish neither broad success nor an online learning advantage.

## What happens on contact

[TT2191](../tt2191_contact_steps/summary.json) instrumented the first ten 480 Hz contact samples on each of 49 × 113 historical native approaches. It checked agreement with TT2160 on the approach, exit and legal outcome. For the 31 selected successful front rim contacts, the median first radius was 86.08 mm. Across consecutive samples one and two, the median decrease was 5.42 mm. The median minimum radius was 76.39 mm. Fourteen crossed within the 76 mm blade radius before separation. Typical contact lasted four samples. The first sample supplied a median 19% of positive forward velocity change.

Excluding repeated elites and final perturbation checks, 127/715 front rim hits crossing onto the face were legal, compared with 84/1,011 staying on the rim. The association does not identify a control that guarantees the transition.

[TT2192](../tt2192_rim_window/summary.json) held the approach constant for eight controls and changed timing and pan in an 11 × 9 grid. On 18 historical development shots, the center returned two. In hindsight pan alone covered two, phase alone seven and both nine. Eight had at least three adjacent successful settings along one axis. Saturation can make adjacent settings produce identical commands. The adaptive search required ten covered and six with adjacent successes, so no adaptive selector was fit. Five fixed choices tied at 5/31 on earlier practice. The first maximum in array order, index 28, gave 5/18 on historical development. This tie rule was chosen after seeing those results. The live drill was its independent check.

## Is centered contact mechanically plausible?

[TT2190](summary.json) screened 524,288 joint postures per historical flight with the learned TT1065 body, approximate face impulse and a no-arm reference trajectory. It used the true trajectory for diagnosis only. Twelve of the cases informed the design. At radius ≤65 mm some static solution appeared on all 49. A no-load travel test left 45 from onset and 45 from tick six. Capping normal speed at 2 m/s left 30. Allowing joint speeds up to 4, 2, 2, 4 and 4 rad/s left 42. Accounting for limited excursion from the stops with a two-control linear ramp left 26. The ramp count varied from 23 at 50 mm to 31 at 76 mm. This heuristic screen cannot certify acceleration, path clearance or a physically executable stroke.

## Reproduction

Run the checkout virtual environment with PYTHONPATH=.:src, MUJOCO_GL=egl and one thread each for BLAS, OpenMP and LP. Run `.venv/bin/python -m pytest -q tests/test_tt2190_speed_envelope.py` against the saved evidence. Full regeneration needs a separate checkout without the generated directories. Use `.venv/bin/python -m scripts.experimental.MODULE` and the matching filenames.

- TT2190 takes no arguments. TT2191 and TT2192 each use `design`, `run SLOT` for 0 through 3, then `report`.
- TT2193 uses `design`, then `play MODE SLOT` and `witness MODE` for direct, initial and prior in slots 0, 1 and 2. Its allocator scans historical artifacts. Preserve the original allocation when replaying once later decks exist.
- TT2194 takes no arguments.
