# TT545 · Qualify attained velocity and face tracking before hitting a ball

**No ball-play controller advanced.** The learned two-output servo reduced average tracking error and average cross-coupling at a similar motor budget, but **none of four held bodies** could generate both required signed normal-speed and pitch spans. The direction of the speed response even reversed in two cases. It did not qualify as independently useful body control. Neither attached natural assay nor a further tuning sweep was opened.

## Actual body practice

The 10 earlier paid TT544 receiver paths had 10th–90th percentile RGB-calibrated attained normal speed −.687 to +.658 m/s and pitch +16.5° to +43.7° in the selected twelve-clock preparation region. TT545 requests changes of ±.28 m/s and ±4.5° in all four combinations about each root's actual nominal prep path. These are exercise goals, not claimed physical limits. At independently reissued early true-camera cues, six genuinely reached training roots each contributed their eight ordinary controls and six physically randomized full five-joint response sequences. A regularized fit uses 336 actually held/body-transition pairs of current measured q, backward encoder change, actual servo error and issued normalized command. It reads no ball labels, contact state, or native racket truth. Each reconstructed prefix and unperturbed exercise reproduces its archived signed commands exactly.

Both body comparisons use the same instantaneous calibrated pose Jacobian directions, fitted physical actuator model, RGB-camera schedule and .43 L2 signed rate ceiling per control. The basic servo treats the normal-rate and pitch channels independently. The decoupled version matches both in a joint solve with penalties on unintended lateral/vertical center movement. Both get new encoders at each control. The old nominal body path is visible **as an instruction for the assay only**. It is never a teaching action sequence or a deployment input. Native racket center and orientation measurements separately verify the actual physical result without giving state to either actuator.

| Four source-held bodies, eight achieved comparisons per body | Basic | Learned decoupling |
| --- | ---: | ---: |
| Median normalized joint-task error | 1.626 | 1.462 |
| Median normalized cross-coupling | .759 | .652 |
| Median orthogonal center excursion | 14.9 mm | 14.6 mm |
| Sum of actual body-window control norms | 14.725 | 15.288 |
| Both intended signed spans met | 0/4 | 0/4 |

| Held body | Signed speed span, basic → decoupled | Signed pitch span, basic → decoupled |
| --- | ---: | ---: |
| 3829 | −.261 → −.160 m/s | 2.29° → .34° |
| 12213 | .162 → .218 m/s | 1.92° → 2.49° |
| 3557 | −.297 → −.123 m/s | 4.61° → 5.14° |
| 4197 | .118 → .112 m/s | .12° → −.23° |

The predeclared gate requires at least two held bodies to attain both .20 m/s speed separation and 5° pitch separation in the requested directions. The two partially informative improvements are different: 12213 gains forward-rate authority without adequate pitch travel, and 3557 gains pitch authority while the intended velocity contrast remains reversed. This is not an arbitrarily failed scalar tracking target. It shows the two chosen attainable axes did not reliably span what the closed-loop request asked for, despite an average improvement at only 3.8% greater actual effort. The physical held one-clock encoder-change RMS was 10.41 mrad using the new response versus 13.63 mrad with simple last-step persistence and 28.48 mrad predicting zero. Better body prediction still did not certify the desired body control.

All four prior paid source bodies are present as nominal controls, but their ball deliveries were not experimentally perturbed in play after the body gate failed. No claim is made about retaining or losing their actual rally outcomes under the unqualified servo. Four stock-fault receipts and four stock-paid receipts remain unopened in the native pilot. Its guarded code derives requests from the current direct controller's actual next reference and current body rates, never the archived nominal practice path.

This differs from TT429's fixed-face block, TT482's reward-search axes fit to joint response and TT498's forward prediction followed by candidate ranking. TT545 physically tried to track independent achieved outputs before claiming a new stroke. This result favors asking whether an identifiable *coupled* movement can be used, not increasing arbitrary independent task-axis gains.

## Reproduce

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
python -m scripts.experimental.tt545_blade_skill seal
python -m scripts.experimental.tt545_blade_skill body --core 2
python -m pytest -q tests/test_tt545_blade_skill.py
```

[All body results](body-results.json) · [Independent attained-motor qualification and roots](protocol.json) · [Measured local transition fit](effector.json)
