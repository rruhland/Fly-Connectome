# CL1577 · Anticipating the next movement across a skill change

[Protocol](PROTOCOL.md) · [Direct learner](../../scripts/continual/reference_lead.py) · [Replay](../../scripts/continual/reference_lead_score.py) · [Checks](../../tests/test_reference_lead.py) · [Results](results.json.gz)

**Retain the table comparison only.** Anticipating the next pitch request helped reproduce blade speed under a known extra 33.3 ms command delay. The same associations survived six simulated drops. On bounce, starting empty learned just as many hits. On the user's historical recordings, predicting half of the latest change beat the new learner.

## What transfers

Store each short history of requested motion with the next change, once that request arrives. Share examples across pitch axes and both signs. Add the estimated next change to the current nominal request and issue one joint command bounded as in [CL1550](../cl1550_relative_inverse/README.md). No arm model or lookahead into the current movement. The 76 complete scaled CL651 table movements supply 1,140 three-axis transitions or 6,840 individual examples including reflections. Two short windows were excluded. This pilot adds a queue to pitch only between activation and expiry. Pending writes expire immediately. Pan and roll keep their original clock. The optical inputs become stale after a changed response. This is a reissue test on practiced requests.

## Simulated CL1519 drops

Four histories of six. Original CL1519 commands, measured postures, active encoders and contact records reproduced. The brake-bounded practiced requests with fixed initial body input also reproduce CL1550 direct. Four inactive holds were excluded. A powered streak starts at contact two, with face speed above 50 mm/s and rise at least 45 mm before expiry. The first column sums the four first drops. Errors are equal-drop mean absolute next-increment errors in encoder counts. First five refers to transitions in each movement.

| Memory | First | Ordinary contacts | Hits | Offers with ≥1 / ≥2 | Error / first five | Rapid turns issued / measured |
|---|---:|---:|---:|---:|---:|---:|
| Table then continue | 4 | 82 | 25 | 21 / 4 | 1.779 / 1.918 | 56 / 20 |
| Freeze table | 3 | 82 | 23 | 20 / 3 | 2.831 / 4.101 | 61 / 23 |
| Empty then continue | 4 | 80 | 25 | 21 / 4 | 1.751 / 1.958 | 60 / 25 |
| Empty each activation | 4 | 82 | 23 | 20 / 3 | 2.543 / 4.537 | 59 / 20 |
| Reverse prior labels | 3 | 81 | 24 | 21 / 3 | 1.983 / 2.313 | 55 / 20 |
| No lead | 4 | 81 | 23 | 20 / 3 | 4.255 / 6.133 | 76 / 21 |
| Half rate | 3 | 82 | 23 | 20 / 3 | 2.980 / 4.369 | 55 / 22 |
| Full rate | 3 | 81 | 22 | 19 / 3 | 2.684 / 3.422 | 56 / 17 |
| No queue or lead | 4 | 81 | 22 | 20 / 2 | 4.255 / 6.133 | 76 / 25 |

Median one throughout. No triples. With table and continued learning the totals by offer were 4, 4, 5, 5, 4 and 3. The first command matched the empty learner on all 24 and later writes changed on 17. Every powered count matched. Against frozen there were two gains without displacement. On 151901 a third rise of 46.7 mm cleared the threshold vs 44.4 frozen. On 151923 the second rose 49.0 vs 44.5 mm. Omitting the better of these two history gains left one. Reducing the threshold to 40 mm tied both totals at 25. At 50 mm the carried model led 22 to 21. Against delayed no lead, the two gains were 151923 and 151931. Against undelayed no lead there were four gains and one displacement.

Measured speed, jerk per speed and all reversals were 17.80°/s, 535 s⁻² and 253 vs 17.37, 541 and 240 with no lead. Issued values were 28.52, 597 and 362 vs 28.39, 598 and 364. Mean travel in 500 ms after expiry rose from 1.037° to 1.146°. All issued increments respected the current rate, acceleration and travel limits. **At delivery, 18 queued changes exceeded the newly tightened acceleration limit** on both carried and direct. A write sent under the opening cap of seven can arrive when the cap is four. The stricter application check is necessary before crediting the lead.

## Return to table motion

Take an independent copy of each history on each of the first complete scaled CL486 movements from 24 disjoint games. Compare with the same body's original undelayed path at the optical crossing, using the [CL1554](../cl1554_first_return/README.md) blade model. A pass is within 10 mm/s of the original signed normal speed. Gains and losses are for the continued learner against each control.

| Memory | Speed MAE mm/s | Passes /96 | Gains / losses | Center MAE mm |
|---|---:|---:|---:|---:|
| Continue | 4.66 | 90 | — | .205 |
| Before bouncing or frozen | 4.66 | 90 | 0 / 0 | .205 |
| Empty at switch | 10.47 | 48 | 44 / 2 | .494 |
| Reset each | 9.69 | 56 | 36 / 2 | .453 |
| Reverse prior labels | 23.41 | 0 | 90 / 0 | .781 |
| No lead | 12.03 | 38 | 54 / 2 | .457 |
| Half rate | 7.90 | 76 | 16 / 2 | .270 |
| Full rate | 7.28 | 78 | 14 / 2 | .545 |

The table associations helped here. Only three command sequences changed after bounce practice vs before and no crossing changed speed. Against no lead, measured speed rose from 6.96 to 7.22°/s and jerk per speed rose from 595 to 670 s⁻². The corresponding issued values rose from 15.05 to 15.09°/s and 608 to 843 s⁻². No native-speed table contact or legal return was tested.

## Recorded requests on Desk 65

Replay [public 41–58](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv) separately from the table bank, predicting each recorded request from earlier ones. No reissued motor behavior. Over 395 transitions the carried error was 1.373 counts vs 1.247 at half rate, including 1.517 vs .873 on the first activation. On the last eight activations (197 transitions) it scored 1.310 vs frozen 1.533, empty 1.264, zero 1.599, half 1.169 and full 1.371. First-five error was 1.502 vs 1.680 half and 1.481 empty. It predicted none of the 20 immediate direction changes with at least one count on each side and made five false calls. These are request changes, distinct from observed physical reversals. No physical or safety conclusion.

## Reproduce

Use the repository Python, C++17 and public Git object. The runner checks dependencies and opens its destination exclusively. The scored run used 21.79 CPU seconds including children, about 22.08 with shutdown. Two pytest passes used about 2.25 additional CPU seconds. Five tests passed after generating the evidence.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 1 .venv/bin/python -c 'from scripts.continual.reference_lead_score import main, Path; main(Path("/tmp/cl1577.json.gz"))'
taskset -c 1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_reference_lead.py
```
