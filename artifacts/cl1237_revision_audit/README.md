# CL1237 · What did continuing to learn add?

[Protocol](PROTOCOL.md) · [Independent replay](../../scripts/continual/revision_audit.py) · [Results](results.json) · [Tests](../../tests/test_cue_play.py)

**Most fourth-contact timing improvement came from earlier practice.** On [CL1236 continual](../cl1236_cue_play/README.md), updating the motor timing fit reduced mean absolute error from 19.70 to 19.13 ms on the same twelve fourth approaches. Starting from zero and learning during that installation gave 25.94 ms. The all-approach result is less favorable. Starting from zero actually beat both motor fits on that history.

Each comparison receives the exact same command and image history. Score before accepting the next delayed camera lesson. Keep a model from [CL1235](../cl1235_cue_lessons/README.md), update it with a reset at every drop, update it throughout each installation, or start each installation with zero coefficients and the same diagonal regularizer. A compact model includes the paddle speed estimate. The motion model also uses the joint history. Actual collision times only grade predictions. All values are mean absolute error in ms.

| History | Approach | n | Model | Original clock | Retained | Within drop | Continual | From zero |
|---|---|---:|---|---:|---:|---:|---:|---:|
| CL1232 fresh | All | 88 | Motion | 25.10 | 22.77 | 22.71 | 22.38 | 22.69 |
| CL1232 fresh | All | 88 | Compact | 25.10 | 21.44 | 21.41 | 21.16 | 23.72 |
| CL1232 fresh | Fourth after pair | 13 | Motion | 32.38 | 20.87 | 20.87 | 20.56 | 23.85 |
| CL1232 fresh | Fourth after pair | 13 | Compact | 32.38 | 19.36 | 19.36 | 18.96 | 24.22 |
| CL1236 continual | All | 94 | Motion | 26.87 | 24.53 | 24.47 | 24.21 | 23.34 |
| CL1236 continual | All | 94 | Compact | 26.87 | 24.13 | 24.07 | 23.77 | 24.34 |
| CL1236 continual | Fourth after pair | 12 | Motion | 32.70 | 19.70 | 19.70 | 19.13 | 25.94 |
| CL1236 continual | Fourth after pair | 12 | Compact | 32.70 | 19.60 | 19.60 | 19.12 | 25.30 |

There were 44 and 46 usable lessons. Of those, 30 and 31 followed a contact that failed the powered-hit criteria. All had a corresponding contact ordinal, although ordinal agreement cannot establish exact association. There were 34 and 36 touches without a matched provisional forecast. The advantage of continual over retained stayed positive outside the best room for both models on all approaches and on fourth approaches, but under two milliseconds summed outside the best room in every fourth comparison. The rosters share releases and are development evidence. No behavioral or real-world inference from these prediction differences alone.

Run `python -m scripts.continual.revision_audit`. Python CPU 1.84 s.
