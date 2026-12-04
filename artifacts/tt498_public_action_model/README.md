# TT498 · Predicting a correction before the arm moves

**The arm predicted its approximate pose better, but not the small difference that decides whether a corrected stroke pays. Neither controller advances.** On 12 new full TT478 points, a simple prospective control went from 30 to 41 legal, powered returns, but all-start median fell from 1 to .5 and playable zeros rose from two to three. Two long compact rallies drove the total. No genuinely lost incoming was rescued under a verified identical prefix. The improved learned predictor did not qualify for that exam.

## Short-horizon causal model

TT495 could identify good corrections when given the motion the blade *already achieved*. TT498 predicts its joint encoders, calibrated blade geometry and inbound optical path from the current and preceding public samples, its own past command and reference, and the feasible direct correction it could issue now. Nominal motion and optical flow are fitted from 2,170 causal windows across 57 ordinary measured releases. A separate physically paired model estimates the action's incremental motion at 2–14 clocks. The archive has 100 actual paired branches. No future issued commands, teacher, opponent target, hidden true pose/contact, or near-side simulator rollout enter the predictor. The existing TT482 actuator comparator receives only the calculated current feasible correction repeated over the horizon, not its real future issued sequence. All 40 archived delayed branches reproduced the corresponding real *current* command. Raw DeepField and the actual TT478 far player were otherwise unchanged.

The prospective body/vision predictor is followed by the TT495 observed-return fit. It has a fixed .08 legal-probability advantage rule and does not affect play before an actual late public receive cue. At the cue it chooses only the sign of a direct observation-dependent correction. It does not queue a stroke. Every archive prediction leaves the entire measured release out of each fit.

| Archived late evidence | Persistence | Learned nominal + TT482 | TT498 learned response | Predict no change |
|---|---:|---:|---:|---:|
| Relative ball/blade position RMS at 8 clocks, 40 arms | 132.6 mm | 45.5 mm | **36.8 mm** | — |
| Signed encoder change RMS at 8 clocks, 30 paired options | 121.0 mrad | 121.0 mrad | 44.4 mrad | **42.6 mrad** |
| Signed radial separation RMS at optical plane passage | 83.1 mm | 56.4 mm | 20.0 mm | **17.2 mm** |
| New actual answered restores selected, of 4 possible | 2 | 0 | 0 | 0 |
| Protected legal receives lost | 0 | 0 | 0 | 0 |

Absolute placement and signed effects are different. Passage timing error for the learned model was 1.13 clocks, when the actual signed change of passage time had only .35 clocks RMS. It predicts signed radial direction on 7/11 material pairs and still loses to no change in magnitude. The basic persistence selector is much worse as a motion predictor; its two archived rescues were not evidence that it should win in ordinary points. It was frozen as the comparative control before the new practice. The learned predictor's initial fixed progression gate failed.

## Actual additional acquisition

Twelve new practice points ran to native termination. Four physically missed and four paid receipts from distinct points, two of each per width, were selected by the preassigned public cue/hash rule. The program played all 32 alternatives to normal termination, including the previously missing positive sagittal direction at the same genuine late cue. All 32 moved at least .085 in a normalized joint command. The actual course costs were 53.2 CPU seconds for ordinary controls and 219.6 for physical alternatives.

| Direct correction | Actually new powered | Actual lost paid | Paired visible departures | Material upward / forward changes |
|---|---:|---:|---:|---:|
| Lateral − | 0 | 0 | 8 | 1 / 1 |
| Lateral + | 1 | 1 | 8 | 2 / 2 |
| Sagittal − | 1 | 1 | 6 | 3 / 5 |
| Sagittal + | 0 | 2 | 2 | 0 / 0 |

Those two enacted rescues were on **one** incoming ball. The newly acquired observations provided material forward changes at six distinct releases and upward changes at four, without filling absent departures as zero. The refit with the complete release left out selected the real powered rescue on `9935/2` (1 → 2, with another earned branch reaching 7), but also lost the previously paid `3679/1` (1 → 0). It ranked one new powered return and one protected loss. Actual eight-clock signed-joint error **49.9 vs 47.4 mrad** again loses to no change. No learned weights were promoted. `3199/1` shows why an extension by itself does not justify intervening everywhere. Its unchanged score was 1, and its four equal-scale branches reached 15, 0, 2, and 0. Independent action-only replay verified the 9935 and 3679 scores and clear physical geometry in all five arms.

## Frozen prospective full games

All twelve originally sealed new assessment points are included. Counts are own official legal returns, with a separately verified powered opponent reply for each return in this sample. Three identical no-feeds are neither arm misses nor successful returns. No game/roster was discarded or adjusted. The complete exam cost 127.5 CPU seconds including both arms. The first exam dispatch stopped before a completed row because a string path was passed to a `Path` reader. `exam-path-repair.json` records the type-only adapter. The original course source hash, checkpoint bytes, assignments and scoring stayed unchanged.

| Assigned width | Raw full-point scores | Frozen prospective control |
|---|---|---|
| Compact | 2, 1, 0*, 6, 6, 8 | 1, 2, 0*, 5, 14, 16 |
| Lateral | 0, 0*, 0*, 6, 0, 1 | 0, 0*, 0*, 3, 0, 0 |

`*` is a genuine no-feed. Median on the nine playable points was 2 for both. Compact totaled **23→38** and lateral **7→3**. Three points improved, four shortened and five tied. Nineteen actual receipts got material corrections. Over **18 verified identical arrivals** (including nine shared playable openings), no real near fault was corrected. One identical previously paid opening `9903` was lost. The two largest gains begin by changing an earlier *already legal* stroke, at the fourth or fifth receipt, not by saving the original ending shot on the same incoming ball. After the far opponent chooses a different reply those later arrivals are no longer paired. An independent issued-action replay verified `4847` 6→14 without invoking the near policy, with 16,848 native CAD checks, 15.78 mm minimum clearance and no penetrations.

**Decision** · Close this predictor rather than increase the horizon or choose the model with the highest total. Under exact real action comparisons, the weak cases had only one rescuable incoming across four new misses, and protected shots were readily broken. Conditional learned geometry is still useful feedback during practice. A higher-leverage next test would seek a materially different, physically earned early movement on the opposing lateral receipts, then train from multiple actually won and protected downstream continuations. Another fit on the same authority-limited corrections would not solve either shortage. The original TT493 held roster remains unopened.

## Reproduce

Run from the project environment with `PYTHONPATH=.:src`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MUJOCO_GL=egl` for physical replay.

```sh
python -m scripts.experimental.tt498_public_horizon
python -m scripts.experimental.tt498_physical_course acquire --cores 2 4
python -m scripts.experimental.tt498_exam_resume --cores 2 4
python -m scripts.experimental.tt498_course_audit
python -m scripts.experimental.tt498_native_witness --core 4
python -m pytest -q tests/test_tt498_public_horizon.py
```

`protocol.json` and `physical-protocol.json` pin the original methods and rosters. `archive-identification.json` and `acquired-identification.json` preserve released-out estimates and actual outcomes, including geometric gap proxies for all missing departures without assigning them a velocity. `native-complete-results.json`, `native-paired-audit.json`, and both native witnesses document the physical controls and no-feed accounting.
