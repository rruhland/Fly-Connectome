# CL777 · Earlier feedback changed motion but saved no fourth hits

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/feedback_memory.cjs) · [Direct controller](../../scripts/continual/feedback_control.cjs) · [Streams](../../scripts/continual/feedback_control.py) · [Verification](../../scripts/continual/feedback_control_score.py) · [Results](results.json)

**Stop this update.** On the last four offers of each six-drop stream, carrying the learned corrections improved the pair count by one against unchanged, tied it through fourth on every single start and lost one through fourth against the frozen snapshot. A one-count signed correction also saved the pair. During acquisition, carry lost two sequences through fourth in aggregate vs unchanged.

| Variant | Initial 8 through fourth | Later 16 pairs | Later through fourth | Active hits | 140–180 mm | Terminal near Ready | Jerk / speed s⁻² | Travel after expiry ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Carry | 3 | 13 | 7 | 47 | 8 | 4 | 635 | 1.63 |
| Unchanged | 5 | 12 | 7 | 46 | 12 | 4 | 594 | .75 |
| Reset each drop | 4 | 12 | 7 | 46 | 9 | 4 | 588 | 1.39 |
| Freeze after two | 3 | 13 | 8 | 49 | 9 | 2 | 624 | 1.59 |
| Previous label | 5 | 13 | 7 | 47 | 7 | 3 | 634 | 1.45 |
| One signed count | 4 | 13 | 7 | 46 | 10 | 3 | 631 | 1.46 |

All columns after the first outcome refer to later offers. All six variants missed activation on 77711, with six passive contacts and zero movement. It stays in every behavioral denominator. Two later drops per variant had no active hits, and 13 had active second contacts. No early writes. Carry had seven still open at two seconds, seven settled, two edge losses and 16.88 measured reversals per moving second vs 16.20 unchanged. Carry made 49 effective corrections on 65 eligible cues, 14 on opening. It completed 63 lessons and received 54 optical labels. Measured movement differed before contact three on all 15 starts that activated.

## What the learner could teach itself

The independent movement review suggested learning earlier actions from subsequent feedback. At the first two consecutive rising velocity marks with a current forecast, estimate lift from the observed displacement and velocity, nominal plane and gravity. Retrieve a correction from similar prior discrepancies, time remaining, issued references and pending speed. Use a Gaussian weighted average with .25 mass at zero. Change only one current three-joint pitch increment. Quantization and the existing limits still apply.

On the next two exchanges, compare the base motor's bounded proposal with what that same motor would propose on the same actual joint history if the original request were still current. Use the sum of those differences for the earlier lesson. The learner's additional correction cannot be its own target. Weight the lesson by progress toward the 16 cm outgoing speed when the next optical label arrives. Keep missing outcomes at unit weight. No backpropagation or true collision labels. The mismatched comparison assigns the preceding lesson's output. Snapshot freezes this memory only. Each variant retains the original within-drop adaptation, tool prior and supplied geometry. No previous bounce rehearsals.

Four independent histories change and restore tool and actuator order on offers three and five. Camera, settling direction including zero, and the unannounced .70/.84 restitution from contact two vary. Each history reloads its serialized memory after every drop. The verifier reproduces unchanged via an independent CL761 instance, all 144 action streams from saved public packets and all actuator and collision paths. No waiting-only intervals beyond the pre-release half-second, active table test or hardware. The [imitation learning discussion](https://underactuated.mit.edu/imitation.html) motivated attention to feedback on states actually visited. This is a learner-generated comparison with no expert action labels.

Use the CL775 environment. Generation and scoring about 482 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.feedback_control
python -m scripts.continual.feedback_control_score
python -m pytest -q tests/test_feedback_control.py
```
