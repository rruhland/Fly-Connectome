# CL436 · Precontact warnings failed to transfer between two players

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/exit_warning.py) · [Records](results.json) · [Command verification](../../scripts/continual/exit_warning_reissue.py) · [Reissue counts](reissue.json) · [Tests](../../tests/test_exit_warning.py)

**Stop before changing the motor.** A forecast made six controls after the ordinary cue identified the direction of four of ten later contacted faults in each stream. The screen required at least five in each. It also warned on 17 of 41 legal later returns with the queued camera, well above the 10% limit. Every correctly directed warning on later faults occurred below 1 m at actual contact.

Train on the 24 [CL405 fixed](../cl405_experience_attention/README.md) games and assess the 16 [CL431 reset](../cl431_phase_preview/README.md) games, then reverse. The first group had regular images. The second had blocks of eight, four, zero and eight ticks of extra latency. The players differ in anticipation, rate quantization and sensor history. The comparison cannot isolate the camera's contribution. The 41 feeds had unique IDs and unique nine-component position, velocity and angular velocity tuples. One unplayable feed generated no decision. All 136 arm opportunities entered assessment. Both groups have prior development exposure, including inspection of CL431's low third-shot failures.

## How much was simply recognizing low balls?

Each cell for later offers counts correctly directed warnings / all warnings on contacted faults, then false warnings on legal returns. Each stream had ten later contacted faults. The 11 ordinary and three queued complete misses are included separately below.

| Rule | Ordinary faults | False / 21 | Queued faults | False / 41 |
|---|---:|---:|---:|---:|
| Full public state | 4 / 6 | 1 | 4 / 10 | 17 |
| Cue forecast and requested side | 3 / 6 | 1 | 4 / 9 | 16 |
| Forecast height alone | 0 / 0 | 0 | 1 / 2 | 6 |
| Warn below 1 m, predict direction from height | 3 / 8 | 8 | 5 / 9 | 18 |

The fixed height gate tied the full rule at eight correctly directed warnings overall and produced eight additional false warnings. On actual contacts below 1 m the full rule warned on 6/7 ordinary and 9/9 queued faults, and on 1/3 and 7/11 wins. At higher contacts it correctly directed zero of three and zero of one, with 0/18 and 10/30 wins flagged. Actual contact height is a grading variable only. One more correct direction than the cue-only model across 20 later contacted faults offers little evidence for additional joint feedback.

## Outcomes and missing information

| Full rule | All offers | False / wins | Correct direction / contacted faults | Warned / misses | Unreadable departures among contacted faults |
|---|---:|---:|---:|---:|---:|
| Ordinary opening | 24 | 6 / 21 | 1 / 2 | 1 / 1 | 1 |
| Ordinary second and third | 35 | 1 / 18 | 4 / 10 | 5 / 7 | 0 |
| Ordinary all later | 42 | 1 / 21 | 4 / 10 | 7 / 11 | 0 |
| Queued opening | 16 | 11 / 13 | 2 / 3 | 0 / 0 | 0 |
| Queued second and third | 24 | 7 / 18 | 3 / 5 | 1 / 1 | 1 |
| Queued all later | 54 | 17 / 41 | 4 / 10 | 3 / 3 | 4 |

Second and third offers are a subset of all later offers. All 96 legal returns supplied optical departures. Of 25 contacted faults, five lacked a measurable departure. These were ordinary 7795 and queued 11008, 9131, 3081 and 12572. All 15 complete misses lacked a departure. No missing observation earned direction credit. Across all failures, including misses, the rule correctly directed 5/24 ordinary and 6/16 queued. On the four queued games ending with exactly two returns it identified the two short departures, incorrectly predicted short on 8413, and lacked a departure label on 12572.

## Decision timing and supervision

Reissue the original players from public observations. All 7,154 ordinary and 7,527 queued commands, request records and queued age estimates matched. For CL431 the raw archive contains images before delivery. The adapter delays those packets as the original evaluator did. Only the player's visual age estimate enters the public features. All 136 cue clocks matched recomputation. The decision reads through cue +6, including that tick's joint state and reference. A synthetic branch perturbs only the first joint rate at +7 by 0.1 toward the opposite sign. Each first difference followed the last observation and preceded every recorded contact by at least seven controls, allowing for time rounding. None terminated early. This checks a possible intervention schedule. No changed trajectory was simulated.

Fit separate Gaussian plus linear ridge readouts for risk of a public fault and the projected landing point. The full state adds current camera packet, estimated age, encoders, one-tick motion and reference lag to the cue forecast and requested side. All training attempts contribute to risk. Select its cutoff from leave-one-launch-out training predictions on wins, permitting at most 10% false alarms. For the landing readout, require two consecutive visible near-side samples with outward speed above 0.5 m/s between cue +7 and +59. Project the second under gravity and drag to 0.78 m. Score direction by the largest absolute normalized displacement from the center of the opponent's half. A prediction can have the correct direction without forecasting a landing outside the table. This optical proxy omits net and spin effects. No live score, online learning or action benefit was measured.

One core, 0.74 CPU seconds for scoring and 3.19 for reissue excluding imports before the timers. Run from the repository root under CL161 settings.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.exit_warning
.venv/bin/python -m scripts.continual.exit_warning_reissue
.venv/bin/python -m pytest -q tests/test_exit_warning.py
```
