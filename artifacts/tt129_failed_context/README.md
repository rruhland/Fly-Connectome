# Can a remembered scoreless opening change the next direct-joint search?

The ordinary MPC initializes the same random generator at every point. Its motor memory only updates after a real legal return. On exactly repeated incoming conditions, both properties can reproduce a miss without leaving anything for the next search to learn. TT46 penalized already issued movements in a failed context. TT66 chose among existing memory books. This test instead changes where the arm looks for a new direct-joint movement after a failure.

The three prerecorded zero-return practice contexts use releases outside TT124. Repetitions keep the measured opening ball and first independently drawn far target fixed. Any subsequent opponent replies use their own independent seeds. Each repetition is a new regulation native point, with no resets or alternative real stroke inside the point. The drill has a six-return cap and does not enter the ordinary full-game tally. The original centered TT107 motor bank is restored before each point to isolate what cross-point memory changes. The ordinary live motor learner still updates on actual rewarded movements within a point. [Fixed roster, seeds and order](protocol.json)

Plain stock and fixed regulation modes each repeat the opening twice. Both exploratory arms inherit the same first fixed trial on each context, including failures. The blind arm advances its proposal cloud unconditionally per new point. The local arm advances only when its current camera/body key matches a real failed context. Both select among deterministic shifts of the same Gaussian proposal cloud. A scoreless context leaves a negative record rather than a motion reward. Only ordinary referee reward after issuing an alternate joint plan can retain its proposal setting. The local memory never sees card identity, opening/reply seeds, true ball coordinates, or future outcomes. The public key uses camera position/velocity, encoders and prior commanded references.

The underlying TT124 regulation-only generator runs at most once before the first own score. Both exploratory arms use the same 140 proposal candidates and up to 27 regulation confirmations, and protect supported ordinary decisions. This can change proposed candidates without changing a real command if no candidate clears the regulation votes. The audit distinguishes new candidates, physically issued controls, and actual legal returns. A frozen repeat and changed-aim physical test against shuffled context keys and fresh blind exploration opens only if at least one altered setting actually pays after a common failed first attempt.

The separately sealed earlier-reopening test uses a different lesson. Its prior is a *specific confident public forecast* from an actual scoreless point, not a changed label for a hypothetical motion. At the next matching camera/body context, both ordinary near-player support and an earlier physical prediction error allow a single alternate regulation search. The matched unconditioned comparison opens the same search at its second plausible public decision regardless of confidence or earlier outcome. Both use identical Gaussian draws, candidate widths and regulation confirmations. Only an actual new own return opens the changed-aim comparison. This avoids attributing a change in simulated candidate clouds to motor learning when the goalie is still executing the original commands.

Both repeated stock arms on 6500 and 7776 made no return, issued exactly the same commands, and produced identical referee events despite the different unused future reply streams. Both had untouched paid motor memories. Fixed regulation also reproduced both misses. On 6500 it opened a late search window without a legal simulated candidate. On 7776 predicted ordinary support prevented any extra search. On the current bank, 12968 instead made the opening return normally and serves as a protected easy control. [All 12 repeated native receipts](repeats.json.gz)

A confident forecast followed by a real miss records an error of the complete executed policy. It does not establish that one particular 21-frame simulated plan failed as predicted, because the ordinary actor can replan before contact.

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
python -m pytest -q tests/test_tt129_failed_context.py
```
