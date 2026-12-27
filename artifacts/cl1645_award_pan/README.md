# CL1645 · Moving pan at the award before the next cue

**None of six complete misses became legal.** A +0.5 radian preparation repaired the separate contact fault on 12062 at nominal height and retained its shifted wins. All five legal siblings survived every preparation and ending. The positive offset increased rapid measured turns from .83 to 2.92 per branch with the original destination. Keep the original player.

[Locked protocol](PROTOCOL.md) · [Pulse and decoder](../../scripts/continual/award_pan.py) · [Launch replay](../../scripts/continual/award_pan_capture.py) · [Native trials](../../scripts/continual/award_pan_native.py) · [Scoring](../../scripts/continual/award_pan_score.py) · [Full replay](../../scripts/continual/award_pan_verify.py) · [Results](results.json) · [Evidence](trials.json.gz) · [Verification](verification.json) · [Tests](../../tests/test_award_pan.py) · [Hashes](files.sha256)

## One early movement, two possible endings

Reissue all six selected [CL1623](../cl1623_table_context/README.md) openings with both replies. At the preceding public award the old arm had 12–51 idle ticks before the second cue. In 12 ticks move pan by a fixed cubic smoothstep, then hold. Its largest normalized write is below .8. Both continuations received identical early commands and had identical encoder readings through the 12 preparation reads. Preserve every pre-cue ball event.

Use the archived second cue and forecast. Decode toward either the original absolute CL908 joint destination or the lowest model-cost [CL1634](../cl1634_late_meeting/README.md) destination. Both use the first four CL908 movements recomputed from the new reference. Gated selects the latter only for an original predicted gap over 55 mm. On this inspected roster the gate selects all six misses. The offline teacher, archived camera packets and retrospective choices make this a simulation diagnostic. No early action used a later cue, an opponent seed or a physical state.

| Pan, rad | Ending | Nominal contacts | Legal nominal / −1 / +1 mm | Legal all three | Rapid encoder turns |
|---:|---|---:|---:|---:|---:|
| 0 | Original | 6 | 5 / 8 / 9 | 5 | .83 |
| −.5 | Original | 6 | 5 / 7 / 7 | 5 | 2.83 |
| +.5 | Original | 6 | 6 / 8 / 9 | 6 | 2.92 |
| 0 | Fitted | 7 | 5 / 6 / 6 | 5 | 1.58 |
| −.5 | Fitted | 6 | 5 / 6 / 6 | 5 | 3.92 |
| +.5 | Fitted | 7 | 5 / 6 / 6 | 5 | 4.25 |
| 0 | Gated | 8 | 5 / 7 / 7 | 5 | 1.33 |
| −.5 | Gated | 7 | 5 / 7 / 7 | 5 | 3.67 |
| +.5 | Gated | 8 | 6 / 7 / 7 | 6 | 3.83 |

The 72 movements were each tested with three incoming ball heights at the second cue, keeping actions fixed. Recombining the two endings gives gated scores. Across matched intervals from one read before the award to the shortest nominal prefix per branch, a turn requires adjacent increments of opposite sign exceeding .001 in magnitude. A rapid turn follows another by at most three 60 Hz reads on that axis. With the positive offset and original ending, mean summed command variation rose from 3.36 to 4.94, velocity variation from 23.30 to 33.01 rad/s and RMS speed from .89 to 1.01 rad/s. Command turns rose from 1.08 to 1.42. No rapid command turns were observed. The speed difference matters when comparing movement quality.

## What changed at impact

- For 11294 and 10669, the +.5 motion reduced measured pan shortfall at the rounded fitted target tick from .496 and .503 to .095 rad each. Contact moved from 75.94 to 75.16 mm and 75.55 to 63.63 mm from center on a 76 mm blade. Both landed on the arm's own half. The negative preparation lost both contacts and gained a rim contact at 75.98 mm on 11882. That also landed on the arm's half.
- On the contact-fault sibling of 12062 with the original ending, +.5 changed forward departure from −.46 to +2.53 m/s. The contact radius changed from 75.70 to 75.30 mm. Pan error at the rounded target tick remained about .010 rad. This single correction motivates a separate check on the other openings. Even hindsight found zero qualifying paired rescues of complete misses. Do not fit an early selector on this evidence.

## Audit and reproduction

All 36 native launch prefixes reproduce the earlier ball events. Zero preparation reproduces CL1634 cut states, commands, nominal encoder paths, contacts and legal outcomes under all three heights. Each of 216 native scores also passed independent command replay. Eight nominal full-point reissues from launch confirmed the changed award, three contacts and their legal siblings. No new games, deployment, qualification or hardware changes.

Use a disposable checkout with generated outputs absent for regeneration. One native attempt stopped at the exact zero-control comparison because the simulator's internal reference differed from the archived public reference by roundoff. Decoding from the public reference restored exact agreement. The stopped attempt's CPU time was not recorded. Successful CPU seconds were 93.05 capture, 32.05 native grading, 1.08 scoring and 33.14 verification, about 159.32 total. Tests passed separately.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1645_award_pan/files.sha256
taskset -c 4 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_award_pan.py
# Regenerate in a separate checkout only
taskset -c 4 .venv/bin/python -m scripts.continual.award_pan_capture
taskset -c 4 .venv/bin/python -m scripts.continual.award_pan_native
taskset -c 4 .venv/bin/python -m scripts.continual.award_pan_score
taskset -c 4 .venv/bin/python -m scripts.continual.award_pan_verify
```
