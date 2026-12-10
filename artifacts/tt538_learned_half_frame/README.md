# TT538 — a learned missing half-frame at a visible rebound

TT538 tested whether 30 Hz vision can recover some of the 60 Hz interleaving benefit without rendering extra images. It keeps the actual even-clock stereo acquisition and original optics unchanged. The only addition is a one-clock forecast at odd clocks. It does not impute missing detections, alter the estimator's history, or change joint control, the physical arm, or the opponent.

## What was learned

The training split was four disjoint release IDs from the existing TT536 fixed-control optical tapes (3570, 13112, 8899, 3153). Ten usable reversals came from actual odd-phase camera exposures. The latest falling optical estimate and an independently exposed rising stereo estimate define two short arcs. Their intersection estimates an optical reversal surface, and the slope difference estimates the impulse. Training used only those camera estimates and optical timestamps. The frozen model's equal-release medians were 0.7682 m apparent surface, 0.862 vertical reversal ratio, 0.926 forward speed retention, and −0.0105 m/s lateral shift. The fitted horizontal patch limits where evidence is used. These are estimates from stereo, not physical parameters supplied to the learner. TT342 learned an analogous surface from separate 30 Hz arcs and used it for older forecast ages, with no verified rescue. TT353 waited for the first measured postbounce photo. The new supervision is the genuinely exposed missing odd phase, and the deployed output replaces only the specific 16.7 ms unobserved readout into the direct motor controller.

At runtime an odd correction requires a fresh preceding falling exposure and an originally predicted crossing well inside the learned support. No new images, native bounce flags, impact clocks, contact state, or game labels enter the model. The four test releases were 4191, 7047, 6985 and 12791. Their native ball state and bounce timing were used only after producing a prediction to grade errors.

| Held native odd clocks | Count | Position error (stock → learned → actual odd) | Velocity error (stock → learned → actual odd) |
| --- | ---: | ---: | ---: |
| All near inbound | 64 | 3.04 → 1.82 → 1.43 mm | .338 → .108 → .102 m/s |
| Within 25 ms after bounce | 6 | 16.32 → 3.26 → 1.40 mm | 2.878 → .426 → .386 m/s |
| Other inbound | 58 | 1.67 → 1.67 → 1.43 mm | .075 → .075 → .072 m/s |

Only three held predictions changed, all in the immediate rebound group and across two releases. All 58 ordinary flight estimates were exactly unchanged. The optical test passed the frozen gate but had few actual rebounds and does not show the forecaster can replace the useful odd measurements on all approaches. [Frozen source split and gate](protocol.json) · [Learned optical model](transition.json) · [Held results](held-optics.json)

## Native play

The fixed learned readout was then actuated on all eight separate TT536 live draws, using the unchanged joint controller and opponent. These starts are disjoint from all fit and optical audit draws. They are an archival paired pilot stratified by old opening result, not a new representative match qualification. Stock is its exact preserved physical tape.

| Point outcome | Stock 30 Hz | Learned 30 Hz |
| --- | ---: | ---: |
| Actual legal near returns | 9 | 12 |
| Actual powered opponent answers | 9 | 12 |
| Median legal returns per point | 0.5 | 1 |
| Zero-return points | 4 of 8 | 4 of 8 |
| Points with at least five near returns | 1 of 8 | 1 of 8 |
| Delivered receipts | 17 | 20 |
| Missing opening feeds | 0 | 0 |
| Points won | 0 of 8 | 0 of 8 |

Scores in assigned order were `[0,0,1,5,0,0,1,2]` and `[0,0,3,5,0,0,2,2]`. No start lost returns and no opening converted in either direction. Of the paired receipts, 15 came from exactly the same measured far hit, separation and bounce. **None** changed legal outcome. On 7754 (1→3) and 4937 (1→2), the visual prediction slightly changed the incoming stroke while it remained legal, and the next actual offered ball differed. The former moved about 20 cm deeper. The latter moved about 11 cm laterally and 6.5 cm deeper. Both new second balls were returned and answered. This is a modest end-to-end rally benefit on these paired trajectories, not a same-ball rescue.

The actual extra-exposure TT536 system still did more on these starts (23 returns). In particular, its wide 9899 rescue first changed commands on clock 49, before the near bounce at clock 55.25, when the stock track had no accepted optical packet. The actual rebound then lay between odd clock 55 and even clock 56. TT538 emitted no change on this case, and its commands, even RGB, placements and events equal stock. A model of an unobserved rebound is not a replacement for a genuinely earlier image. [Native pair ledger](native-report.json) · [Exact common arrivals, timing and referee outcomes](common-arrivals.json)

Both variants rendered exactly one stereo pair per two control clocks, with no odd renders. Learned inference used 9.58 ms total CPU over 2,098 physical control ticks, or 4.56 μs per tick. Whole-point measured CPU per tick was 12.80 ms for the archived stock and 15.41 ms here. Those figures include different physical continuations and far-carriage work, and do not isolate camera or real-time deadline performance. The camera count and the measured marginal readout cost are the direct cost comparison.

The initial runner's equal-physics check compared a native tuple against its archived JSON list. The 14735 no-change replay independently verified equal actions, events and placements after normalizing to wire values. The revision fixed only that validator, kept every assignment, and resumed from the completed real 15747 point under the originally registered runner. No motor, model, benchmark or output changes were made. The separate default-interpreter preflight tape is retained for provenance and is not counted. [Original native protocol](native-protocol-v1.json) · [Revised validation protocol](native-protocol.json)

```bash
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.experimental.tt538_learned_half_frame fit
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1
taskset -c 2 python -m scripts.experimental.tt538_half_frame_games --core 2
python -m scripts.experimental.tt538_half_frame_audit
python -m pytest -q tests/test_tt538_learned_half_frame.py tests/test_tt536_interleaved_vision.py
```
