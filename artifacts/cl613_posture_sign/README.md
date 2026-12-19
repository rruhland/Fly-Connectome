# CL613 · Separate ball side from posture-dependent base rotation

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/posture_sign.py) · [Verifier](../../scripts/continual/posture_sign_score.py) · [Evidence](results.json) · [Tests](../../tests/test_local_dynamics.py)

The arm model previously fitted to optical markers predicted that switching pan from the negative to positive CL443 prototype moves the racket −.497 m laterally when folded and +.550 m when extended. This direction matched 96 of 97 successful folded CL586 references given the later public cue. We had already seen this reversal. We reproduced CL612's forecast signs and applied this independently learned geometry to them.

| Pan sign matches | All / 76 | Low / 6 | Difficult ordinary / 6 |
|---|---:|---:|---:|
| Ball, predicted posture | 43 | 3 | 3 |
| Ball plus racket, predicted posture | 43 | 3 | 2 |
| Shuffled, predicted posture | 39 | 4 | 3 |
| Ball plus racket, always folded | 44 | 3 | 3 |
| Opposite outgoing | 42 | 4 | 3 |
| Ball plus racket, given elbow family | 44 | 3 | 3 |
| First inward x, given elbow family | 51 | 2 | 6 |

The last two rows use future labels. The last also sees the inward observation and avoids cancellations. The first inward coordinate can differ from the later cue. The scores measure agreement with demonstrations, which need not be unique solutions. The geometry fixes a translation error. There is no evidence for promoting this readout to play.

Run `python -m scripts.continual.posture_sign_score`. Primary implemented and verified this study. Reported CPU seconds were 1.61.
