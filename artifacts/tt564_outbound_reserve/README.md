# TT564 — A center-preserving outbound face adjustment dissipated before the next ball

The arm really moved during outbound flight. By the first observed inward packet, nearly all of that actuator-state change had washed out. Neither sign changed a legal return. The predeclared authority check failed, so the later four archived test cases stayed unopened and there is no new motor learner or fresh-game claim.

## Why this differed from earlier recovery tests

TT39 and TT121 found that the motor state normally settles close to ready before the far strike. TT43 and TT56 moved to fixed or locally chosen receiving hubs, reduced travel constraints, but did not reliably hold earlier paid strokes. TT345 found no useful forecast of the next low arrival from this earlier outward evidence alone. TT417 actually changed inter-stroke recovery and produced one exact practice repair, but its selected damping mode did not transfer and spoiled an earlier paid exact second shot.

This intervention did not attempt to reach a hitherto successful receiving pose, hold the last attained posture or guess the next lane. It asked whether the currently moving recovery target can accept a signed local angular change with almost no planned change in blade center. The readout uses the earlier RGB-calibrated blade centroid/normal map and current encoders to generate a joint-space adjustment. At each permitted clock it recomputes the modest signed tilt around the current inherited direct recovery target. The two signs share the same single .115 rad target request and nominal rate limits. This direction and dose were specified by the researcher. There was no supposedly discovered direction or score-trained outcome in this audit.

It was enabled only after two outward even stereo readings beyond y=.25 m. Native TT478 can physically strike short, so the public cutoff was fixed at y=1.02 m and previously archived contacts were enrolled only at y≥1.12 m. No action reads the actual future far contact or lane. Under loss of a valid current outward estimate the original actor issues its own command. Any exact causal receive trial must additionally verify that all changed commands ended before actual native far contact. Geometry and scoring recorded from the native body were used only in evaluation, not as actor inputs.

[Older recovery measurement](../tt121_recovery_memory/README.md) · [Earlier physically controlled recovery trial](../tt417_recovery_learning/README.md) · [Frozen scope and assignments](protocol.json)

## What physically survived

Four reached cases span compact and lateral receipts, paid and failed outcomes, and both original TT503 and frozen TT553. Each has the zero reissue and both signed outbound variants. All previous near strikes and signed commands up to the intervention matched the original. Every changed clock preceded the same physical far stroke. Seven of eight incoming records matched bitwise. The eighth differs by at most 1.36e−11 in the stored native state fields, including spin, with identical event clocks and identical measured first optical inward input. Both paid controls stayed legal and powered and neither already missed ball was repaired.

| Originally received ball | Zero, positive, negative legal | Face angle difference at first observed inward packet, positive/negative |
| --- | --- | --- |
| 14336/4, compact TT503 | No / no / no | .837° / .586° |
| 8431/3, lateral TT553 | Yes / yes / yes | .045° / .232° |
| 9908/2, lateral TT553 | No / no / no | .008° / .013° |
| 7638/3, compact TT503 | Yes / yes / yes | .843° / .605° |

While active, the signed variants altered 14–16 real controls per occurrence. The median peak physical face difference was 2.14°, maximum 2.39°. Peak actual center shifts across the eight cases were 4.96–6.32 mm. The final changed command preceded far contact by 50–267 ms, with median 75 ms. At the actual far strike the largest encoder difference was .01864 rad. At the first real even inbound observation the largest encoder separation had fallen to **.000355 rad**, and the maximum angular change was **.843°**. Neither exceeded the preregistered .035 rad or 1.5° qualification threshold.

The geometry was useful for separating angular and translational movement during the outward window. It did not provide enough remaining authority when the unchanged incoming motor took over. This is evidence against this sustained-safe-cutoff implementation, not evidence that every conceivable inter-stroke intervention is ineffective. A shorter genuine physical handoff would require better current far-side optical timing, or relaxing the strictly outward-only experimental constraint in a different intervention. Keeping a fixed posture for longer is not an earned remedy.

## Canonical pairing and reproduction

The original receipt flags compared in-memory native tuples against archived JSON lists and incorrectly marked otherwise identical preceding hits as unequal. The canonical report explicitly corrects that comparison on the saved signed/native archives. It changes no commands, geometry, causal criteria or legal counts. The authority gate fails with the corrected physical matches too. The zero cases each reproduced the original signed commands, previous hit and exact target incoming.

[Canonical exact matched report and full body contrasts](canonical-matched-results.json) · [Original first-stage execution ledger](physical-results.json)

```bash
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
python -m scripts.experimental.tt564_outbound_reserve play --core 0
python -m scripts.experimental.tt564_matched_report
python -m pytest -q tests/test_tt564_outbound_reserve.py
```
