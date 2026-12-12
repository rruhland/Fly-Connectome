# Preserve a baseline reference when changing the arm's approach

**Keep the reference-only method.** The ordinary TT553 controller reads both the arm angles and its current target. If a correction changes the target, TT553 can alter its own subsequent movement. Integrating the original controller's intended commands into a separate internal reference recovered two of the three repairs lost under live re-execution.

| Controller receiving the TT721 teaching label | Legal / 10 | Median distance to the tape's handoff |
|---|---:|---:|
| TT722 live | 6 | 100.2 mrad |
| Internal original reference | 8 | 24.7 mrad |
| Internal original reference and encoder correction | 8 | 31.7 mrad |

Distance is the Euclidean norm over joint angles on the eight changed preparations. Both new methods recovered 23 and 43, still missing 16 and 45. At the first cue initialize the separate reference from the actual reference. For ten ticks feed TT553 that separate reference, update it with its own unaltered bounded command, and send the adjusted command to the arm. The late TT655 finish reads the actual measured body, actual integrated reference and fresh camera. The reference-only method always uses the actual encoder angles. The extra encoder correction estimated the effect of the previous command from the learned TT691 response. It offered no additional legal returns here.

All 20 interventions used live optical observations. The issued tapes reproduced events, duration and outcomes on independent native reissue from the first cue. Cost 47.3 CPU seconds. These are ten selected original misses with a teacher choosing corrections. There are no preserved-success controls here. Effect on live play requires a way to choose the direction and phase using only causal observations and the learner's memory.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt723_motor_copy.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt723_motor_copy "$i" & done
wait
python -m scripts.experimental.tt723_motor_copy report
```
