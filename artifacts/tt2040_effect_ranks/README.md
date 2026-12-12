# TT2040–47 · Rising strokes against rapid changes

## Fresh native games

[TT2044](../tt2044_live_lift/online/protocol.json) enrolled 12 fresh TT1366 starts for each role. This was the first live test of the 35 rising programs from TT2036. We chose the 133-example version after inspecting the archived comparisons below. Each role carried memory separately across complete streaks. Only an arm fault ends a streak. The partner answered every legal return in these games. The [audit](../tt2045_lift_audit/summary.json) checked 18,424 commands, awards and the chain of selector updates. An independent Cholesky solve reproduced each choice.

| Selector | Total | Median | Zero | Partner replies | Returned after two consecutive changes in multiple dimensions | Low | Deep |
|---|---:|---:|---:|---:|---:|---:|---:|
| Online | 36 | 2.5 | 0 | 36/36 | 10/16 | 0/4 | 0/1 |
| Frozen | 33 | 2.5 | 0 | 33/33 | 4/12 | 1/5 | 0/1 |
| Ordinary TT994 | 31 | 2 | 0 | 31/31 | 7/10 | 1/4 | 0/0 |
| Cold | 20 | 1 | 0 | 20/20 | 2/5 | 0/2 | 0/0 |

The usual TT994 motor learned on its own actions in every role. On earned replies the selector read a mirrored optical estimate and five joint positions. It chose TT994 or one of 61 earlier programs and generated only that movement. Cold kept the same movements without prior paired examples. Frozen withheld selector updates. Online and cold observed the result of the selected movement alone. No planning, gradients or simulator labels in the player. All tests here used simulation.

The online arm returned 24 of 36 earned follow-ups. It returned 19/27 changes on at least two dimensions, 19/23 lateral changes, 12/17 depth, 9/14 pace, 9/17 angle, 2/3 rise and 18/27 spin. Groups overlap. Three follow-ups changed none of the five bounce dimensions by the specified thresholds, zero were nearly identical. Three used fallback placements, one returned. Opponent contact intervals had 10th, 50th and 90th percentiles of 1.51, 1.72 and 1.89 seconds. Low means a camera projection below 1 m at the arm. Deep means a near bounce at least 1.10 m from the net. [Thresholds](../../scripts/experimental/tt1544_bounce_pressure.py) use actual bounces. A sample with one deep reply cannot establish broad coverage.

### Where the lead came from

[Matched first differences](../tt2045_lift_audit/summary.json) compare identical incoming histories up to the first changed joint command. Against ordinary, stroke 44 saved 14256 and 10954. Stroke 50 lost 7718 and 28 lost 6041. Against frozen, online saved the second follow-up on 10954 and lost the first on 15016. Net zero in both comparisons, plus six against cold. The eight on 10954 alone contributed +7 vs ordinary and +6 vs frozen. No promotion.

[Removing individual observations](../tt2047_carry_effects/summary.json) changed the interpretation of those gains. The selector changed six decisions relative to freezing on its own inputs. On the matched save at 10954, prior wins alone or losses alone both led to the ordinary stroke that returned the ball. No single deletion restored frozen stroke 50. All three effective pairs removed the earlier stroke 50 rim loss on 7718 along with another outcome. On 15016 the stroke 24 rim loss on 15748 was sufficient to veto a winning stroke 24. Removing just that one loss restored it. These are decision checks with prior actions held fixed. Later outcomes on diverged paths cannot be assigned to individual updates.

## Practice and controls

[TT2040](summary.json) used auxiliary contact, approach and departure labels during practice. Eight folds held out entire launches to calibrate predictions using randomized trees. Programs themselves had been developed on the earlier set. Online earned 52/87, frozen 56, binary-only calibration 56, shuffled 52 and ordinary 51. Stop.

[TT2041](../tt2041_expand_practice/protocol.json) replayed 95 additional approaches with 61 alternatives each. [TT2042](../tt2042_more_examples/summary.json) expanded the practice set from 133 to 204. The evaluation followed 87 previously studied TT1366-era arrivals then 24 separate TT1850 arrivals with only chosen feedback carried through. These are isolated physical cuts on recorded paths, including later shots that might never occur in a changed game. Training, assessment and source releases were checked for overlap.

| Practice | Later 87 | TT1850 24 | Total |
|---|---:|---:|---:|
| Ordinary | 51 | 13 | 64 |
| TT1951 original, excluding all-failure rows | 58 | 14 | 72 |
| TT1951 expanded, excluding all-failure rows | 56 | 12 | 68 |
| Original, retaining every failure | 59 | 15 | 74 |
| Best available in hindsight | 82 | 19 | 101 |

[TT2043](../tt2043_learn_relevance/summary.json) optimized cue scales by leave-launch-out reward on 204 examples. The scale fit included every row. With the usual TT1951 supported readout the learned scales earned 70/111 vs 76 when the scale fit used randomly permuted rewards. That control still learned the readout on real outcomes. The scales failed the test. Neither practice expansion nor fitting a diagonal distance established reliable improvement.

## Timing or choice

[TT2046](../tt2046_phase_margin/results.json) reconstructed 31 ordinary and 36 online arrivals. We replayed the actual command tape, all 61 alternatives and each of the 35 rising strokes with its estimated phase shifted one 60 Hz control earlier or later. The player never saw these alternatives. Column zero is the recorded choice on each path. It can be a learned stroke on the online path.

On each path ten of twelve misses had some winning alternative at nominal timing. Nine had a rising solution, five had a rising solution that also worked under **both** shifts. The older 26 had four solutions on the ordinary path and five online. On the online path, only three of eight actual rising wins survived both shifts. Yet changing the timing of the very same stroke fixed just one of eight rising losses, 7718 one tick earlier. Program 44 saved 14256 and 10954 at nominal timing and failed both one tick late. The lost 15016 had 24 legal alternatives, ten rising programs stable under both shifts.

That argues for learning when a whole group of strokes works and localizing negative credit. A stable-only rule could discard valuable saves on hard arrivals. These are simulated practice measurements on actual recorded approaches. They establish neither the next ball nor the real-world tolerance of the arm.

## Reproduce

Run the retained checks from the repository root.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_tt2040_effect_ranks.py
```

Generation from the preceding checkpoint uses the modules below in order. TT2040, 42, 43, 45 and 47 take no arguments. For TT2041 run design, then capture and run for each slot 0 through 3. TT2044 design scans previous manifests, so preserve its stored deck for exact reproduction. For each of online, frozen, prior and cold run play with role and slot then witness with role. TT2046 takes design then run for prior 0 and online 1. Its results file combines report(mode) for each role.

[Contact labels](../../scripts/experimental/tt2040_effect_ranks.py) · [Additional practice](../../scripts/experimental/tt2041_expand_practice.py) · [Controls](../../scripts/experimental/tt2042_more_examples.py) · [Cue scales](../../scripts/experimental/tt2043_learn_relevance.py) · [Native games](../../scripts/experimental/tt2044_live_lift.py) · [Audit](../../scripts/experimental/tt2045_lift_audit.py) · [Phase](../../scripts/experimental/tt2046_phase_margin.py) · [Memory](../../scripts/experimental/tt2047_carry_effects.py)
