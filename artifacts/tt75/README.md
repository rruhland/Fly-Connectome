# TT75 — incoming state from causal cropped stereo

The original unmarked orange ball, fixed camera mounts, ordinary uniform physical opponent, and original centered arm remain unchanged. An electronically aimed 192×192 crop per eye is **rendered at its actual narrower field of view**, not enlarged after capture. Previous RGB detections determine crop centers. Crop opportunities run at 120 Hz in simulation time; the ordinary full-camera tracker updates at 30 Hz. Crop reacquisition normally requests a global pair at 30 Hz, with more requests after failed detections. The native renderer has instantaneous exposure already; no new shutter or blur model is claimed.

An RGB-only ROI translation calibration measured magnification 3× horizontally and 6× vertically (the requested renderer zoom is 6). The ball's ellipse is evaluated in calibrated source-pixel coordinates. Calibration moves only the optical ROI on a fixed startup scene; no true ball coordinates enter it. See `sensor-calibration.json`.

`DenseFlight` adapts TT39's joint translation/spin linearized physical least-squares fit to physical-time windows and the higher-resolution center noise. It fits the causal recent inbound arc or an observed rebound and estimates p/v and spin together. The inherited TT39 height/restitution calibration uses observed RGB rebounds; spin regularization and effective slip were selected by delayed future RGB positions on its separate practice set. Its tuning code reads no native p/v or spin labels. The new center-noise scales were fixed from optical geometry before these held results. No backpropagation, markings, live state, opponent intent labels, targets, release IDs, or future observations enter sensing or action selection. The existing standard tracker remains an explicit fallback.

## Six sealed held action replays

`protocol.json` freezes the three shortest-prefix old missed offers and three shortest-prefix separate routine controls, all release-disjoint from the earlier spin-practice data. `held.json.gz` contains all six completed physical replays and each causal estimate before separately recording evaluator truth. All six issued command/event prefixes exactly match the archived physics. This is a state/recognition experiment; no new motor policy acts in these replays.

Equal-release averages of each release's median absolute error on matched inbound frames:

| Quantity | Existing optics | Dense joint fit |
|---|---:|---:|
| x / y / z position, mm | .442 / 1.428 / .726 | .212 / .311 / .310 |
| vx / vy / vz, m/s | .00656 / .02485 / .01379 | .00179 / .00286 / .01037 |
| x / y / z spin, rad/s | 22.39 / 5.40 / 10.27 | 5.36 / 4.99 / 3.05 |

The numerical improvement is substantial for depth, lateral/longitudinal velocity, and transverse spin. It does **not** resolve the contact bottleneck: of three physically missed old action tapes, standard optics accepts all three, whereas the new fit accepts two. Of three physically legal tapes, standard optics accepts two; the new fit also accepts those two and is unavailable on the third at the decision, so exact standard fallback rejects it. Recognition is 3/6 versus 2/6. The exact-state evaluator classifies all six correctly. One near-bounce fitted vertical velocity is visibly wrong, so raw center coverage must not be presented as usable flight coverage.

There were 1,314 valid stereo observations from 1,409 exposures (93.3%). The six replays cost 965 actual control ticks, 197.87 s wall and 60.25 s CPU; stereo acquisition alone used 41.27 s CPU, 29.3 ms per exposure. Development additionally cost 20 projection-probe ticks and an interface-abort ceiling of 106 ticks (exact aborted count unavailable, disclosed in `development-cost.json`). No completed case was discarded. Detailed per-release metrics are in `held-summary.json`.

TT83 independently paired the same exact observer bytes on four paid-motion forks: fit available at 1/4 decisions despite 675/699 valid stereo exposures. On that one fork the new estimate suppressed an issued motor option which actually missed. This supports one correct rejection; it supplies no new successful return. TT83 owns its complete physical receipts.

## Ordinary actor integration

`tt75_observer_adapter.py` is opt-in. An exposure host supplies actual RGB and public timestamps. TT83's `PublicTracker` bridge supplies the selected joint p/v/spin fit to the unchanged nominal body estimator. The direct field, temporal actor and motor search all use the same selected camera state. If no usable fresh dense fit exists, they retain the existing standard tracking input and direct-field base. Body state is still reconstructed from actual own encoders and issued references.

`ordinary.protocol.json` fixes the first 32 complete TT80 games, the original frozen CARRY checkpoint, budget 28, cap 240 and the complete archived frozen parent. No game or checkpoint is selected by outcome. A disabled first-game check reproduced all 109 commands bitwise and the entire physical event record canonically (`disabled-parity.json.gz`). Initial Python direct equality incorrectly compared live tuple fields with JSON lists; canonical serialization proves equality. Three 109-tick parity/debug replays were paid, total 327 ticks, including the first unrecorded repetition; one intermediate source-hash rejection used zero native control. The final parity uses the same EGL and packed-camera configuration as TT80.

The first dense game completed 0 returns versus the parent's 0, with 29 dense and 80 fallback decisions. Its audit write then rejected a NumPy boolean; only the recorded flag was converted to a Python boolean, with no inference or action change. This additional 109-tick completed game is charged and its failure log is retained. The identical fixed first32 course was restarted after that serialization correction.

An initial32-game run is invalid instrumentation (`ordinary-context-failure.json.gz`): after closing the first crop renderer with the wide GL context current, the stock camera kept a frozen prior frame. It cost3,243ticks/161.57s wall/41.39s CPU and is fully retained. A340-tick issued-prefix causal comparison proved the failure and fix: unsafe secondgame0/171valid stereo, own-context close secondgame170/171. No sensing/fit/motor rule changed. The initial static-scene close check was nondiagnostic because a frozen identical frame passes it.

The corrected runner also uses a fresh actual arena and camera per game, maintaining the normally initialized persistent actor, bank and serial. Two complete disabled games reproduced the archived parent exactly: 0 and13 returns, all1,449 actual commands bitwise and all physical events canonically identical (`fresh-disabled-parity.json.gz`). The same768-row earned bank digest remains unchanged. The valid first32 course began only after that check passed. The valid actual dense first32 course uses `ordinary-dense-fixed.json.gz`; all completed assigned games, fallback counts, selected observations, physical actions, true uniform requests and returns are retained. The completed comparison is reported below.

Reproduction (from repository root):

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
/workspace/Fly-Connectome/.venv/bin/python -m scripts.experimental.tt75_incoming_state run --out /tmp/tt75-held.json.gz
/workspace/Fly-Connectome/.venv/bin/python -m scripts.experimental.tt75_ordinary_play dense --n 32 --out /tmp/tt75-ordinary.json.gz
```

The stored source-hash protocol must remain unchanged. Original held-source and carried-checkpoint files are required.

## Completed original32

The high-rate joint observer scored **122 returns versus147** for the original stock parent, with6 improved games and13 worse games. First legal offers were22/30 versus23/30; later legal offers100/122 versus124/147. All32 assigned games count. This observer is rejected as a standalone broad improvement.

There is one actual same-incoming first-offer rescue (assigned index27, 0→9 whole-game returns): its entire command and physical event prefix matches the parent until tick40, after the first far contact. Two other first offers were lost (indices25 and29); this is not evidence of broad robustness.

All completed actor loops used14,680 actual control ticks and1,298.26CPU seconds, versus17,006ticks/441.73CPU seconds for the parent. Stereo produced27,800/29,348valid packets; dense estimates supplied1,994/2,691 observed search-window decisions. Sensor+fit cost was5.81CPU seconds per actual legal offer.

The environment vanished after30completed games. A restored-environment109-command/event replay matched exactly, then the final two games were resumed from the saved point-boundary checkpoint (2vs11 and11vs3). The final receipt's124.76s wall/112.39s CPU describes only that resumed suffix. Full original wall/initialization CPU is unavailable; per-game loop CPU above is preserved. One interrupted point31 had unrecorded work (at most24,000control ticks); it is explicitly charged as unknown rather than omitted or assigned a fabricated count.

The separate learned contact study (`contact-learning/public60.json`) uses only cached public RGB positions from133 observed bounces/10releases (80incoming,53outgoing). In five train6/calibration2/test2 release partitions, continuous-force forecasts reduced held vertical position error5.897→5.292mm versus a learned instantaneous reversal; minimum-frame error4.946→3.789mm. Nominal90% bands covered89.60%. It used0new control ticks and1.26CPU seconds. This motivates a causal learned contact filter, not a deployment claim.

The prepared original `tt75_online_play.py` and `tt75_causal_return.py` experiments were not executed. The full cohort rejected the original joint observer; subsequent work targets learned finite contact instead.

## Continuous-contact filter, coarse training

The first causal ensemble filter uses learned normal-force dynamics and RGB-derived tangential impulses. It receives only current/past optical centers, with an ensemble Kalman update. Its six replayed action tapes remained physically exact. Recognition rose from3/6 to4/6, but the motivating15541 instantaneous vertical-velocity error worsened0.183→0.798m/s while reporting sigma0.129m/s. That overconfidence rejects this coarse-trained model for controller promotion. The120Hz public point tape is now retained for every replay; native values remain evaluator-only. The next test collects appropriate high-rate optical practice before learning the same force family again.

## High-rate public practice and model consistency

Fixed first12 CARRY tapes were assigned for public120Hz data. The360CPU-second bound retained10 complete tapes plus803ticks of tape11:8,555actual control ticks,360.19CPU seconds and729.29s wall. All completed tapes reproduced their physical event logs exactly; the incomplete tape is censored, not a failed source replay. The public NPZ contains camera centers, standard tracking estimates, own encoders/references and acquisition flags, with no native ball/reward labels. It yields152 optical reversals/11releases (90incoming,62outgoing).

With physical-time windows and public instrument noise, continuous-force held optical MAE was2.262mm versus2.489mm for a learned instantaneous reversal. The corresponding filter still classified only3/6 held tapes correctly and had0.532m/s vertical-velocity error at15541, worse than the original arc's0.183. It is not promoted.

A training/inference inconsistency was then identified: fitting kept pre-bounce vertical acceleration constant across the rebound, while inference uses velocity-dependent drag. Its vertical drag contribution changes sign at rebound. This biases learned restitution/damping; higher sample rate alone cannot repair the wrong forward equation. The next refit corrects that equation for both model families on this unchanged public bank; all pre-fix artifacts are retained.

The corrected same-bank refit is `public120-drag.json`: held optical MAE is2.571mm for instantaneous reversal and2.226mm for continuous force, with nominal90% coverage86.51% and88.98%. Its frozen filter (`held120-drag.json.gz`) still recognizes only4/6 physical tapes, loses legal10762, and has0.520m/s vertical-velocity error at15541. All965 actual issued ticks/events remain exact; this test cost45.26CPU/95.61wall seconds. Better held position forecasts have not produced a reliable contact state. This model is rejected for motor deployment; training and inference still differ in the fitted constant lift approximation versus the full spin-dependent runtime force.

## Forward prediction separated from the learned motor representation

`tt75_predictor_play.py` tests a separate integration hypothesis. The original30Hz observations continue to feed the direct field, temporal features, motor-fragment queries and reward archive. Only the forward physics model receives the causal high-rate p/v/spin estimate. Unsupported frames use the exact standard tracker. No fitting, crop rate, noise, motor budget or carried bank changes. The pixel-exact TT91 CulledMono renderer reduces capture cost; its RGB/fit/action parity receipts are separate.

The complete known diagnostic uses the first ordinary control and all three first-offer changes from the original32 (indices1,25,27,29). A passive high-rate sensor reproduced the ordinary control's1,340commands and every event exactly. Forward-only scores are10,5,4,2 versus stock13,5,0,4:21returns versus22, compared with10 total under the original all-channel integration. All four first legal offers are now answered versus3/4 stock. The central opening rescue at index27 has exactly shared commands/events through tick61, after the actual far hit, so it is a same-incoming physical conversion. Whole-game losses of3 and2 on two other streams still count. This is a known diagnostic, not independent qualification or broad net improvement.

The four complete games cost2,274actual ticks,153.65CPU/309.93wall seconds, with627upgraded and1,647fallback decisions. There were4,321/4,546valid stereo exposures; sensor+fit cost3.76CPU seconds per actual legal offer. `forward-only/diagnostic-summary.json` records all paired contrasts. The unchanged next32 TT80 cards (indices32:64) are separately sealed in `fresh-dense.protocol.json`; the first8 complete stock and forward-only games are the initial screen. There is no within-game endpoint selection or outcome-selected checkpoint.

Before any enabled fresh outcome, `fresh-screen-rule.json` fixes continuation: complete the remaining 24 only if the first eight candidate games have strictly more genuine returns than paired stock and lose none of stock's answered first legal offers. Otherwise stop after eight complete pairs.

`tt75_delayed_rgb.py` is a preliminary public-only reliability check. Both p/v estimates use the same causal acceleration fit and short Taylor extrapolation, scored against delayed observed RGB centers at 16.7, 33.3 and 66.7 ms. A fixed ridge selector learns from optical errors with equal release weights; it reads no reward or evaluator fields. On the four known diagnostic releases, leave-one-release-out errors are 11.15/20.77/51.13 mm for standard optics, 3.26/9.87/35.54 mm for dense, and 3.23/9.81/35.44 mm for the selector. In the motor search window, errors are similar between sensors: 6.23/17.70/57.65 versus 5.65/17.46/58.04 mm. The selector supplies little extra benefit. This common Taylor model omits paddle contact and the full angular transition model; these numbers cannot prove better action scoring or justify deployment. A subsequent source audit verified that this exact standard checkpoint has no rotation callback and its nominal angular belief is zero; the earlier concern about an unknown angular belief was overly broad. The Taylor study does not use angular state, so its numerical p/v results are unchanged. `delayed-rgb.protocol.json` seals an additional release-disjoint test on the fresh eight receipts before their enabled outcomes exist.

## Untouched forward-only screen8

All eight assigned games completed: **60 returns versus27** stock, with paired deltas0,+1,+2,0,+19,+9,0,+2. First offers are6/8 in both arms; later offers54/60 versus21/27. Both original zero-return openings remain zero. The immutable `forward-only/fresh-*-screen8.json.gz` receipts and checkpoints preserve all outcomes before continuation. The predeclared rule passes, so the unchanged next24 were completed and are reported separately below. The original 768-row motor bank remains frozen.

The candidate used6,463actual commands,429.73CPU/574.20wall seconds and252.28sensor+fit CPU seconds. Dense fits were used at197/278actual search starts;12,297/12,922valid crop opportunities should not be confused with that decision coverage. The control used3,386commands and226.02CPU/485.37wall seconds, including passive sensor instrumentation. See [the mathematical input and timing contract](forward-only/input-contract.md) for the exact policy/forward-model separation and limits of the current causal attribution.

On six entirely disjoint release IDs from these eight receipts, the fixed public-only Taylor selector again adds negligible benefit: at16.7/33.3/66.7ms, dense errors4.255/12.735/44.712mm versus selected4.258/12.728/44.687mm. These are delayed optical forecasting results, not proof of action scoring. No selector is deployed.

## Completed forward-only32 and failed confirmation

The full fixed course finished at **148 returns versus140** stock. That aggregate masks the failed independent confirmation: initial8 scored60 versus27, but the reserved24 scored88 versus113. First legal offers over all32 were22/30 versus24/30; later offers126/148 versus116/140. In the confirmation24 alone, first offers were16/22 versus18/22 and later72/88 versus95/113.

The two confirmation opening losses (assigned indices40 and59) have identical actual far-contact, near-bounce and reception-line fingerprints in both arms; commands/events remain identical until control77 and71 respectively, both after the far hit. No old first miss was rescued. `fresh32-summary.json` retains every incoming fingerprint and all paired outcomes. The prospective TT137 application gate fails: confirmation returns regress and two matched opening losses have no offsetting rescues. No TT137 application or online update experiment was run from this worker. The complete combined observer is **not qualified for promotion**, despite the positive initial screen and slightly positive whole-course sum.

All32 games in each arm count. Dense used17,080 actual control ticks, stock16,472. The original768-row earned motor bank stayed frozen throughout. Camera opportunities were34,146 with32,425 valid stereo centers; dense state was used at515/723 actual search starts. Sensor+fit used680.77CPU seconds,3.82CPU seconds per actual legal offer.

| Arm and segment | Returns | Run CPU seconds | Wall seconds |
|---|---:|---:|---:|
| Stock passive sensor, initial8 |27|226.02|485.37|
| Dense forward-only, initial8 |60|429.73|574.20|
| Stock passive sensor, confirmation24 |113|875.09|1159.54|
| Dense forward-only, confirmation24 |88|748.76|1001.68|

Run clocks exclude Python module-import startup; complete actor-loop CPU and all segment clocks remain in the receipts. Stock timings include unused high-rate acquisition, so they are instrumentation costs rather than a bare-stock performance claim. A source-audited four-way state attribution is in [attribution.md](forward-only/attribution.md): lateral/depth prediction improves while vertical prediction worsens, and a small spin benefit does not explain the whole physical result.

The scoped adapter separately passes native composition equality (`install-equality.json.gz`): disabled ordinary scores1 with215 commands, enabled scores3 with392 commands. Every action, referee event, placement, score, search, memory digest, motor audit and non-clock planner counter matches the respective saved arm. Enabled mode additionally matches every public center, forward-source decision and dense p/v. The607 actual controls cost32.38CPU/76.49wall seconds. Three zero-native contract tests also pass. This verifies the integration boundary for separately declared experiments; it does not rescue the failed sensor qualification or demonstrate new motor learning.
