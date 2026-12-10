# TT550 · Does the arm have a predictable coupled direction that changes with its body state?

**The learned state dependence did not qualify.** No new native ball trials or posture exercises were run. Additional dependence on current encoders, rates and servo lag made signed achieved-effect prediction worse on held actual commands than shared actuator sensitivity evaluated in the current blade geometry. The stock arm and earlier tests are unchanged.

The question was whether the failures to separately command face and velocity in TT544 and TT545 concealed one reliable *coupled* axis. The proposed live action would be a current bounded joint increment along an available, body-conditioned sensitivity direction, using only current/past optical/encoder state and the real servo reference. No target flight, prior pose schedule, hard-coded velocity ray, or pulse duration would be shipped. This differs from TT522's fixed drive along measured motion and TT535's fixed normal pulse. But using it in play requires evidence that the proposed dominant mode would actually move the arm in its predicted direction.

## Actual evidence, before any new shots

All six distinct TT545 physically enacted motor-practice roots teach the model. At each of four different held roots, the eight existing body-control alternatives and unchanged reference share an exact first tactile-free current body packet. The audit verifies common public camera, joint q/q history and reference, plus the independent native physical pose used for grading. There are 29 physically issued alternative commands after excluding negligible signed changes (<.027 normalized L2). The data never supply practice goals, relative instruction paths or already observed next encoders as live features. Only the independent native post-command blade velocity and pitch measure the achieved target. Units normalize .28 m/s speed and 4.5° pitch equally.

Both fits use the same learned nominal-body response and physical current blade map. The strong comparator learns one constant input-to-encoder sensitivity. The alternative adds regularized interactions with current q, measured backward joint rate and actual reference lag. Both map the same predicted zero state and enacted candidate command into current blade geometry, and subtract their zero-change outcome **before** comparing. Whole roots are held out. Thus pure improvement at predicting the arm's usual ongoing motion cannot improve this differential test.

| Actually issued held effects | Constant actuator slope + present geometry | Conditioned slope + same geometry |
| --- | ---: | ---: |
| RMS error of signed change | .063 | .085 |
| Average achieved-effect cosine | .408 | .245 |
| Within-root ranking concordance of effect magnitude | .667 | .644 |
| Mean interpolated local authority of chosen coupled direction | .199 | .129 |

Zero change gives .090 RMS. The more general model only improves one of four held roots and fails the signed-effect gate. The authority calculation interpolates within the two-dimensional span of observed physically issued commands at that root. It is not proof that a new SVD-derived command would attain that effect or score a return. The dominant direction inferred with the added state terms did not even win that favorable diagnostic.

The evidence supports using the shared actuator model with known nonlinear present geometry for bodily estimates, but not adding state-dependent actuator interactions here or deploying an unverified “compensation” direction. The test does not rule out learning a coupled body skill under better excitation or over multiple observed control steps. It does not measure successful returns, and no held paid or missed ball was altered.

## Reproduce

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1
python -m scripts.experimental.tt550_attained_mode
python -m pytest -q tests/test_tt550_attained_mode.py
```

[Archive and predeclared gate](protocol.json) · [All issued alternatives and achieved effects](held-body-effect.json)
