# Can a remembered scoreless opening change the next direct-joint search?

The ordinary MPC initializes the same random generator at every point. Its motor memory only updates after a real legal return. On exactly repeated incoming conditions, both properties can reproduce a miss without leaving anything for the next search to learn. TT46 penalized already issued movements in a failed context. TT66 chose among existing memory books. This test instead changes where the arm looks for a new direct-joint movement after a failure.

The three prerecorded zero-return practice contexts use releases outside TT124. Repetitions keep the measured opening ball and first independently drawn far target fixed. Any subsequent opponent replies use their own independent seeds. Each repetition is a new regulation native point, with no resets or alternative real stroke inside the point. The drill has a six-return cap and does not enter the ordinary full-game tally. The original centered TT107 motor bank is restored before each point to isolate what cross-point memory changes. The ordinary live motor learner still updates on actual rewarded movements within a point. [Fixed roster, seeds and order](protocol.json)

Plain stock and fixed regulation modes each repeat the opening twice. Both exploratory arms inherit the same first fixed trial on each context, including failures. The blind arm advances its proposal cloud unconditionally per new point. The local arm advances only when its current camera/body key matches a real failed context. Both select among deterministic shifts of the same Gaussian proposal cloud. A scoreless context leaves a negative record rather than a motion reward. Only ordinary referee reward after issuing an alternate joint plan can retain its proposal setting. The local memory never sees card identity, opening/reply seeds, true ball coordinates, or future outcomes. The public key uses camera position/velocity, encoders and prior commanded references.

The underlying TT124 regulation-only generator runs at most once before the first own score. Both exploratory arms use the same 140 proposal candidates and up to 27 regulation confirmations, and protect supported ordinary decisions. This can change proposed candidates without changing a real command if no candidate clears the regulation votes. The audit distinguishes new candidates, physically issued controls, and actual legal returns. A frozen repeat and changed-aim physical test against shuffled context keys and fresh blind exploration opens only if at least one altered setting actually pays after a common failed first attempt.

The separately sealed earlier-reopening test uses a different lesson. Its prior is a *specific confident public forecast* from an actual scoreless point, not a changed label for a hypothetical motion. At the next matching camera/body context, both ordinary near-player support and an earlier physical prediction error allow a single alternate regulation search. The matched unconditioned comparison opens the same search at its second plausible public decision regardless of confidence or earlier outcome. Both use identical Gaussian draws, candidate widths and regulation confirmations. Only an actual new own return opens the changed-aim comparison. This avoids attributing a change in simulated candidate clouds to motor learning when the goalie is still executing the original commands.

Both repeated stock arms on 6500 and 7776 made no return, issued exactly the same commands, and produced identical referee events despite the different unused future reply streams. Both had untouched paid motor memories. Fixed regulation also reproduced both misses. On 6500 it opened a late search window without a legal simulated candidate. On 7776 predicted ordinary support prevented any extra search. On the current bank, 12968 instead made the opening return normally and serves as a protected easy control. [All 12 repeated native receipts](repeats.json.gz)

A confident forecast followed by a real miss records an error of the complete executed policy. It does not establish that one particular 21-frame simulated plan failed as predicted, because the ordinary actor can replan before contact.

## Diversity and earlier gating results

Across nine preassigned drills per diversity arm, both scored only the three routine 12968 openings. Both made nine legal own returns across those points. All six extra scans took place on 6500 and changed their proposal clouds. The context-selected phase ordinals were 1, 2 and 3, compared with 1, 5 and 7 for the blind arm. Each arm assessed 420 nominal candidates and neither found a legal motion. No actual command before the first return or miss changed. The late-gate scheme earned no retained rescue, so its prospective frozen test did not open. [All controlled discoveries](practice.json.gz) · [Compared proposal and action counts](report.json)

| Reproduced miss | Local reopening tick | Arbitrary tick | Local actual first returns | Arbitrary actual first returns |
| --- | ---: | ---: | ---: | ---: |
| 6500 | 69 | 74 | 0 | 0 |
| 7776 | 77 | 82 | 0 | 0 |

All four early probes replaced a command before the first outcome and touched the incoming ball. All four shortlists had nine nominal legal and jitter-supported candidates out of nine. Nevertheless all four failed the real referee and no rewarded movement was added. The local rule advanced the intervention by five controls compared with arbitrary timing, but did not recover a point. The planned lease was eight ticks and would expire before the actual contacts at ticks 86 and 97. Intervening stock searches did replan through warm and other candidates. This alone cannot tell whether the selected motion was wrong or simply was not carried through contact. [Sealed earlier hypothesis](reopen-protocol.json) · [All four matched early trials](reopen.json.gz)

## Selected motion through impact

The two selected local motions were recreated from the original optical inputs. Every issued command before the decision, all five candidate-cloud hashes, and the selected forecast matched. Each accepted regulation rate tape was then issued once without later planner replacement, up to its physical terminal event. Both runs carried it through the predicted impact window. Both touched the ball, and neither made a legal return. Both stayed clear over 366 full-CAD solver samples. No motor reward or qualifying game was added.

| Native case | Twin impact time after fork | Actual impact | Twin ball height at impact | Actual ball height | End |
| --- | ---: | ---: | ---: | ---: | --- |
| 6500 | 272.9 ms | 272.9 ms | 1.0034 m | 0.9945 m | Fixture contact |
| 7776 | 331.25 ms | 329.17 ms | 1.0105 m | 0.9883 m | Own half |

The physical 7776 contact was 75.0 mm from blade center despite a predicted 60.5 mm. The physical starting ball positions were only 4.0 and 2.6 mm away from their twin estimates. This does not isolate ball estimation error from later contact/body modeling error. It does rule out merely committing longer as a recovery on these two exact offers. There was no frozen or nearby transfer trial because neither adaptation earned a physical rescue. [Fixed commitment qualification](commitment-protocol.json) · [Both actual motion and twin tapes](commitment.json.gz)

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
for step in seal repeat practice retest; do
  nice -n 6 python -m scripts.experimental.tt129_failed_context "$step" || break
done
python -m scripts.experimental.tt129_failure_report --verify
python -m scripts.experimental.tt129_reopen seal
nice -n 6 python -m scripts.experimental.tt129_reopen run
python -m scripts.experimental.tt129_reopen verify
python -m scripts.experimental.tt129_commitment seal
nice -n 6 python -m scripts.experimental.tt129_commitment run
python -m pytest -q tests/test_tt129_failed_context.py
```
