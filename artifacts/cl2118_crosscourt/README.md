# CL2118 · Reuse the wide stroke after a large recovery error

**Four additional returns on 265 later approaches with no loss of a prior nominal award.** The shoulder, elbow and wrist moved less smoothly on this subset. Keep the result for development, check a smoother transition before combining it with the [low stroke](../cl2117_low_return/README.md). These are local opportunities, not complete games.

- On 343 distinct earlier approaches after a prior shot, the player returned 283. Always applying the [wide stroke](../cl2091_rally_action/README.md) immediately returned 273. Continuing the current movement for the first four commands before trying that change gave 277, gaining nine and losing 15. Merely keeping the CL2091 support criterion gave +2 and fewer stable awards.
- [Earlier outcomes](development.json.gz) suggested two situations where the arm might benefit from its other movement. The elbow may be much farther from its requested position than usual. The visible track can also produce a large correction to when the ball is due. Use these two public signals within existing support. At the fifth observation, use the transferred drive if elbow angle minus target exceeds or equals the earlier upper quartile of .305 rad, or the arrival forecast has changed by over four control intervals. The threshold and use of both signals were selected on development histories. No simulated search occurs in the player.
- [Choice](choice.json) and [selection criteria](REUSE.md). When recalibrating without each of six source families in turn, 17 uses produced no extra nominal returns and one fewer stable return. Which observations qualify depends on the prior history. Do not call the development improvement robust or attribute it to within-game learning. The policy remains fixed.
- The [native check](verified.json.gz) verifies every public action on the new histories to numeric tolerance and compares a full reissue after all preceding development prefixes have been excluded. Identical earlier public cue, last request, measured starting posture, reference and five camera observations count once. Both carry and frozen archives are represented. Performance here is conditional on arrival after a previous recorded stroke. No conclusion about how the opponent would answer or which of these approaches a changed policy will reach.

| Historical arrivals | N | Applied | Legal before → after | Stable before → after | Early before → after |
|---|---:|---:|---:|---:|---:|
| Development | 343 | 89 | 283 → 288 | 270 → 275 | 38 → 39 of 44 |
| Later CL2100 | 86 | 5 | 77 → 78 | 74 → 74 | 16 → 16 of 17 |
| Later CL2109 | 179 | 14 | 152 → 155 | 145 → 147 | 16 → 17 of 19 |

Stable requires a legal landing at nominal and both ±1 mm incoming height shifts with identical actions. Seven gained and two lost stability in development. Three gained and one lost later. Early is one of the first three opportunities in the initial exchange. In the 19 later applications, no sampled overlaps and closest clearance 14.20 mm through the tested stroke. 27,180 control writes reissued across development and later approaches.

**Movement tradeoff.** On the same part of the approach before contact or the first termination, measured RMS angular speed fell 1.85→1.81 rad/s, jerk relative to speed rose 677→806 s⁻² and the rate of sign changes across the arm rose 13.95→18.40/s for later activations. Issued normalized jerk went 373→746. Sign changes include those at very low speed. Development measured jerk went 775→783, issued 1,105→841. The later result deserves scrutiny even though there are relatively few changes. Look for evidence of when to start correcting and how to continue a previous rate without extra reversals.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/crosscourt118.py) · [Tests](../../tests/test_crosscourt118.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.crosscourt118_cases
taskset -c 0 .venv/bin/python -m scripts.continual.crosscourt118_fit
taskset -c 0 .venv/bin/python -m scripts.continual.crosscourt118_verify
taskset -c 0 .venv/bin/python -m scripts.continual.crosscourt118_score
.venv/bin/python -m pytest -q tests/test_crosscourt118.py
```
