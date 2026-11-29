# Can optical motor predictions distinguish two legal departures?

This is a paired study of the original centered SO-101 in MuJoCo. It separates two questions that had been combined in prior outgoing rerankers. Can the same pre-contact camera and encoder state predict what two different bounded motor programs will do to the ball? If it can, does the difference identify which stroke will lead to more returnable **actual** replies?

## What is matched

- The frozen TT55 schedule contains 32 development and 17 held releases. At the first different command, the actions and physical events before it match. Both actions subsequently earned an actual legal return in their original records. TT55 then reproduced both current legal strokes and assigned the real continuously reactive opponent six new common goals per pair. A stock observer-driven player attempted each reply. No score prior to this action fork is counted as an effect. [Frozen assignments and physical outcome files](../tt55_paired_afterstate/README.md)
- TT133 replays each common prefix from the original release through the original 30 Hz RGB and 60 Hz motor clock. Both analytic branches start from that single observed history. Their proposed targets are the absolute references reconstructed from up to 34 known future **issued** commands. These archived, physically paid tapes are an off-policy probe. An online actor does not have them. Unissued commands or future camera frames never initialize the private optical model. [TT133 assignment and hashes](protocol.json)
- The native model forecasts far landing coordinates and velocity at blade separation. An extrapolated landing after a virtual separation that does not qualify as an internal legal return is only an analytic feature. It never makes a candidate legally eligible. A separate evaluator loads true ball and body state at the same tick to locate residual optical uncertainty. The evaluator is not an input to either fit or any policy. [Development data](train-forecasts.json.gz) · [Held data](held-forecasts.json.gz)
- Least-squares residual models compare flight features alone against added hypothetical nearest-contact ball position, face normal, gap and joint velocity. An objective combining individual and signed pair errors chooses the model and regularizer by leaving out whole development releases. A separate minimal readout transfers **achieved** departure coordinates from training to the TT82 partner simulation's estimated mean reply height. That readout uses TT82's independent continuous goals, not the six actual held outcomes. It is held fixed when tested on either raw or calibrated optical forecasts. [Development-only model selection](development-fit.json) · [TT82 independent partner forecasts](../tt82_partner_model/README.md)

No fit uses final point reward, the future live opponent target, or the held scored replies. The most conservative check only lets a learned choice replace the nominal tactical cost choice if **both** candidates remain legal under the nominal and both fixed optical perturbations, the proposal stays within the earlier `.88` tactical cost budget, and the expected height ranking agrees across those hypotheses. The perturbations vary longitudinal position, height and inward velocity. They are a small local stress test, not calibrated uncertainty bounds. [Existing tactical cost and checks](../../scripts/experimental/tt38_joint_mpc.py) · [Earlier lead-arc tactical reranker](../tt102_outgoing_rebound/README.md)

## The motor differences are measurable before contact

The nominal model predicted both already-paid strokes legal on 16 of 17 independent forks. Both options stayed legal in all three optical hypotheses on 15 of 17. Among virtual legal candidates the reconstructed signed command rates agreed with the issued tapes to `4.9e−14` at most. An evaluator-only exact state made the separation-velocity contrasts match to `3e−13 m/s` mean error or less per coordinate. The isolated native scorer is not an exact event referee around net cords and a snapshot taken during sustained table contact. One held exact-state net cord has the precise departure velocity but only a gravity-extrapolated landing in the comparison.

| Actual outgoing contrast | Material actual pairs | Nominal correct sign among observable pairs | Nominal median paired absolute error | Learned correct sign |
| --- | ---: | ---: | ---: | ---: |
| Lateral landing ≥ 5 cm | 13 | 12/12 | 1.05 cm | 12/12 |
| Landing depth ≥ 10 cm | 7 | 5/7 | 7.95 cm | 5/7 |
| Lateral separation velocity ≥ 0.20 m/s | 5 | 4/4 | 0.025 m/s | 4/4 |
| Inward separation velocity ≥ 0.35 m/s | 7 | 6/7 | 0.087 m/s | 6/7 |
| Vertical separation velocity ≥ 0.30 m/s | 3 | 3/3 | 0.058 m/s | 3/3 |

Median absolute error in the table is computed over all 16 comparable forks, not just material ones. On 5335 the simulator missed both physically successful strokes under all three optical hypotheses. Its stock camera state was 20.5 mm low and underestimated upward speed by 0.72 m/s just after the incoming bounce. The true-state evaluator reproduces both strokes. This does not imply that sensor error was the cause of every ordinary rally loss. [All forecast contrasts, per-release outcomes and bootstrap intervals](forecast-report.json)

Development favored a heavily shrunk flight-only correction. Its cross-release objective was .48325 versus .48344 with no fit. Adding virtual blade geometry and rates did worse even at maximum tested shrinkage (.486). The frozen learned correction did not increase a material-sign count anywhere on the held set. Its largest mean error improvement was 3.35 mm on depth contrast, with a 95% release-bootstrap interval from −2.10 to +8.72 mm. Plain three-hypothesis averaging added one correct sign on depth and one on inward velocity without producing a protected tactical switch.

## Direction control did not identify a better rally choice

The cheap five-feature height readout is not TT82's full native surrogate. It discards true spin and positional details at separation. Even fed actual achieved departures, it did not recover the strong TT82 mean-height rank. It is useful here as a bounded test of a cheap policy, not a limit on all future opponent models.

Using the raw or calibrated optical predictions, this inexpensive readout offered just one material switch against nominal tactical cost. On 11133 its preferred stroke produced **0 of 6** actual next legal returns, versus **5 of 6** for the nominal-cost choice. It also failed one of two optical legality perturbations. The protected rule made no changes across all 17 forks. The more powerful TT82 forecaster initialized on actual full departures and a separate ten-draw experiment suggested one option on six forks at the 15 mm height threshold. All six matched the nominal tactical choice. With tactical fallback on the other forks it makes no changes either. A perfectly informed hindsight choice using these same two archived strokes would gain at most 7.35 percentage points over a coin flip on these six already measured draws. That is a sample upper bound with access to actual future scores, not a repeatable benefit.

This supports using the native optical model to screen whether two feasible motor candidates can create noticeably different trajectories. It does not support reranking ordinary play by a small expected-height change or promoting this calibration. No new whole points were played. A next receiving intervention should demonstrate a new **physically paid** option on independently selected incoming misses, or a wider and repeatable effect family that still pays under real replies. It should not spend more games calibrating the same modest pairwise ranking. [TT113 physically different action families](../tt113_outgoing_families/README.md) · [Earlier episodic-action negative control](../tt112_motor_utility/README.md)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt133_departure_calibration train
python -m scripts.experimental.tt133_departure_report fit
python -m scripts.experimental.tt133_departure_calibration held
python -m scripts.experimental.tt133_departure_report held
python -m pytest -q tests/test_tt133_departure_calibration.py tests/test_tt55_paired_afterstate.py tests/test_tt42_private_init.py tests/test_tt102_outgoing_choice.py
```
