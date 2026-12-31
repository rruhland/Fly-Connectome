# CL2092 · What the camera had delivered when Ready read the arm

[Standalone offline reader](ready-clock.pyz) · [Demo results](demo.json) · [Three file examples](review.json) · [Experiment](summary.json) · [Snapshot comparison](snapshot.json)

**Preserve waiting observations and the time each frame became available.** On 16 simulated drops with two rendered cameras, the active learner earned nine single awards versus seven with the same policy frozen between drops. Neither achieved consecutive awards. Both gains came on interpretations of the same historical release. The research cue also fired on **all eight moving hand-supported balls**. The simulator blocked these before issuing anything or learning. This component cannot authorize release, motion or a physical trial.

## Try it without the simulator

Download the one program. Use Python 3.10 or newer in its folder. On macOS or Linux use `python3` in place of `py -3`.

```powershell
py -3 -I -S -B ready-clock.pyz demo
```

Each history starts fresh. In `mjpg-ready`, the first lesson changes 21 proposed movements on the second drop. At the first difference, the simulated learner proposes a five-count wrist change and the frozen learner proposes eight. The logged issue is five. The next wrist change is zero. The arm can keep responding to earlier targets. Drops five and eight stop on simulated active timing faults. Their preceding lessons survive and neither adds a new one.

The two projected histories show the same presentation with and without one flagged missed idle read per drop. [CL2085](../cl2085_ready_transfer/README.md) skips every update after that gap. Here seven lessons survive in either history. There is no inserted reading, imputed action or camera interpolation across the gap.

For a local example put [001.json](../cl1952_field_receipts/example/001.json), [002.json](../cl1952_field_receipts/example/002.json) and [003.json](../cl1952_field_receipts/example/003.json) alongside the program.

```powershell
py -3 -I -S -B ready-clock.pyz review 001.json 002.json 003.json
py -3 -I -S -B ready-clock.pyz review 001.json 002.json 003.json --json
```

The copies yield one, two and two cumulative updates, matching CL2085. For private offline use, the input is an ordered series of saved [numeric Ready v3](../cl1952_field_receipts/README.md) non-demo desk PAN copies with desk1, pause2 and react1 and the same held reference. Use plain local filenames. Keep inputs and output private. The program rejects links, overlapping clocks, changed targets between attempts, mixed recording types and malformed records. It prints a report only after validation. It never writes files, loads checkpoints or connects to a device. It cannot tell whether the grip, camera or installation changed. Include earlier records again in order to reconstruct memory.

**Wait** excludes the activation read. **Logged** counts observed active exchanges. **Proposed** counts enabled shadow movements. **Overlap** requires both and a valid receipt. **Changed** compares against fresh memory on identical observations and logged receipts. Measurements always follow the logged issues. JSON adds blank and multiple batches, receipt delay from sampling, pitch disagreement with observed issues and measured intervals after retained targets. A gap, substitution, hold or late receipt during movement blocks the lesson. A valid ordinary optical expiry can close a useful attempt.

## Timing and continual learning

The [portable actor](../../scripts/continual/ready_clock92.py) uses the CL2085 active pitch law at the observed neutral reference. It learns a speed-dependent rebound curve from supported optical turns and estimates arm response from earlier differences of measured joints and acknowledged references. It never proposes a preparation. Every prediction precedes the logged request and receipt. Logged activation, the derived vertical point, scene identity and contact labels are excluded. Terminal feedback can close a measured interval without producing a command. Learning commits only after full validation. The older timing and lag features remain indexed by read, so tolerance of modest clock variation does not establish invariance to it.

The [strict reader](../../scripts/continual/field_receipts.py) checks each recorded `idle_gap` against the [pinned waiting rule](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_pipeline.py). Outside the usual 16–55 ms it requires an 8–85 ms interval with prior waiting, unchanged reference, zero request, no write or retention. The shadow must also still be waiting with no pending receipt. All 64 simulated 66.7 ms gaps recovered the original rolling issue sequences, including 1,535 active predictions and 53 lessons that CL2085 lost. Their frequency in physical waiting is unknown.

[Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) contains 205 completed active R8 exchanges. Sample intervals span 32.07–34.52 ms. The median status read took 10.941 ms and median sampled-to-acknowledged time was 7.580 ms. Only 21 of 225 side samples predate activation. The public extract omits most of the wait, numeric wrist observations and absolute reference history. It cannot reproduce a full hardware session. A v3 file already pairs its marks. Never re-pair those marks or recover missing exposures from a later read.

The [responsive simulator](../../scripts/continual/ready_clock92_stream.py) retains [CL2087](../cl2087_joint_clock/README.md) velocity, the original blade and 22 native physics samples per 30 Hz interval. It measures the fractional encoder at sampling and continues the preceding reference until the new acknowledgment. Independent camera buffers use both stamp and completion time at the consuming read. The reactive waiting period uses only recent completed native side frames. The measured active schedules come from the corresponding 51–58 time series. They start at the research cue. Waiting reads and the first active status assume the median duration. Later successful intervals and status durations use the rounded public values. Where write vs retention differs, use matching stage medians. Extend short clean traces at nominal cadence with corresponding stage medians. The 378 active rendered exchanges included 58 such substitutions and 22 extensions. When interrupted, end at the reported relative gap with no recovered status or receipt. No verified restart is simulated.

## Paired results

The same eight historical releases recur under eight [inferred desk models](../cl2048_desk_fit/README.md). Each model starts with the same acquired skill and empty local memory. The rendered subset uses the first two models with 640 × 480 MJPG streams. These are familiar, hypothetical releases. The early registration and waiting clocks, camera processing, dynamics, terminations and post-trial hold are simulated. The research cue replaces Ready's own release detector. Logged active behavior and unobserved simulator state never select a movement.

Each row includes waits. Counts ≥1 / ≥2 / ≥3 require successive impacts starting at the second contact, with rising blade speed over 50 mm/s and simultaneous 45 mm ball rise and separation before expiry. Sum adds streak lengths. No main condition reached four.

| Camera | Observation and acknowledgment schedule | Engage | Updates | ≥1 / ≥2 / ≥3 | Sum |
|---|---|---:|---:|---:|---:|
| Projected, 64 | Initial batch, 30 Hz | 53 | 53 | 41 / 11 / 3 | 55 |
| | Rolling, 30 Hz | 53 | 53 | 41 / 11 / 3 | 55 |
| | Rolling with missed idle read | 53 | 53 | 41 / 11 / 3 | 55 |
| | Reactive waiting | 59 | 59 | 43 / 11 / 2 | 56 |
| | Plus observed active intervals and delays | 59 | 59 | 43 / 11 / 4 | 58 |
| | Plus interrupted statuses | 59 | 43 | 44 / 11 / 4 | 59 |
| | Same with learning frozen | 59 | 0 | 42 / 6 / 2 | 50 |
| MJPG, 16 | Initial batch or rolling, 30 Hz | 13 | 13 | 9 / 0 / 0 | 9 |
| | Reactive, observed, with interruptions | 15 | 11 | 9 / 0 / 0 | 9 |
| | Same with learning frozen | 15 | 0 | 7 / 0 / 0 | 7 |

- Rolling at fixed cadence changed five projected command histories and no awards. Reactive waiting shifted all 53 common engagements by an average absolute 12.3 ms. Six awards gained and five lost. Adding measured active timing changed 55 histories and two awards, both in one room. Interruption cost 16 updates and altered later decisions, including one opening gained. This does not establish a benefit from faults.
- With interruptions, learning changed 51 projected and 13 rendered issue histories after identical prefixes. Every change reached a distinct rounded encoder reading at a shared time. First offers matched exactly. On later projected offers the sum was 49 vs 40, with ten awards gained and one lost. Omitting the best room leaves +4. Later MJPG totals were seven versus five, with one gain per room on the third release.
- Measured travel in the half second after expiry averaged 7.84 vs 16.08 nominal counts projected and 5.49 vs 15.03 rendered. Measured jerk per speed rose from 498 to 525 projected and 498 to 538 rendered. On 11 of 14 resolved rendered intervals with retained targets the encoders kept changing. Hold frames after expiry never enter the learner.
- No stationary hand triggered. Moving closed fingers triggered all eight times. [Reconstructed numeric prefixes](supported.json.gz) show different observations before all eight false cues, yet seven coincided with free engagement. This is a failure of the paired test. Each prefix ends at the rejected proposal without a receipt, grade or lesson. The offline scene label only blocks simulated output.

### Which side of the encoder read?

In an [exploratory repeat](SNAPSHOT.md), the earlier camera snapshot left 13 rendered engagements, seven openings and one pair. Refreshing at feedback time admitted 253 of 596 side frames and 135 of 537 paired wrist marks that finished processing during the status read, counting wrist reuse. This gave 15 engagements and nine openings while losing the pair. Projected engagements rose from 49 to 59 and total awards from 48 to 59 while losing the sole four. Refreshing matches the pinned [Ready snapshot](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready.py) and affects subsequent waiting and learning. Neither schedule earned eight.

## Reproduce

[Protocol](PROTOCOL.md) · [Replay and score](../../scripts/continual/ready_clock92_score.py) · [Tests](../../tests/test_ready_clock92.py) · [Checksums](files.sha256)

Across the main roles all 21,324 exchanges, including 12,443 active decisions, replayed exactly from the synthetic v3 numeric contract. Reintegrating issued references at their acknowledgment times reproduced the rounded encoder samples and dense trajectory hashes through the hold. A 60-tick reversal at fixed delay reproduced all 1,320 field samples of CL2087. The code reads the public commit via `git show` without executing it. The portable demo needs only Python. For simulation use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the pinned public commit. These commands verify existing outputs. Append `--record` to create missing generated outputs in a separate checkout, keeping both protocol files.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 4 .venv/bin/python -m scripts.continual.ready_clock92_panel proxy
taskset -c 4 .venv/bin/python -m scripts.continual.ready_clock92_panel mjpg
taskset -c 4 .venv/bin/python -m scripts.continual.ready_clock92_witness
taskset -c 4 .venv/bin/python -m scripts.continual.ready_clock92_score
taskset -c 4 .venv/bin/python -m scripts.continual.ready_clock92_snapshot
taskset -c 4 .venv/bin/python -m scripts.continual.ready_clock92_build
taskset -c 4 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_ready_clock92.py
sha256sum -c artifacts/cl2092_ready_clock/files.sha256
```
