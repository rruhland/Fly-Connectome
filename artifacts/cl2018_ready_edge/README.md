# CL2018 · See how a previous drop changes the next proposal

The [offline Ready review](ready-edge.pyz) runs the [CL1992 learner](../cl1992_edge_return/README.md) on saved numeric observations. It shows when past experience first changes a rounded pitch proposal and what the recorder actually issued. It has no hardware, camera, network or launcher interface. **This is a replay tool. It cannot run the arm, authorize a movement or establish a physical bounce.**

On three synthetic Ready examples, the second drop changed on **8 of 15** shared reads after learning from the first. The third changed on **10 of 17**. An interruption in the third recording prevented the learner from retaining that drop.

## Try it without an arm

Download [ready-edge.pyz](ready-edge.pyz) to an empty private folder and open a terminal there. Use standard Python 3.10 or newer. No checkout, package installation or physical setup is required. On Windows use PowerShell. On Linux or macOS replace `py -3` with `python3`.

```powershell
py -3 -I -S -B ready-edge.pyz demo
```

The demo replays four six-drop histories from simulation. Each starts from the same practiced motor. With the empty-paddle angle measurement, the weak example produced 0, 1, 0, 0, 0, 0 powered returns. The lively one produced 1, 3, 6, 2, 2, 4. The two other histories remove the angle input and replay their own recorded motions. The tool checks that the proposed actions match each simulated trajectory before displaying its archived scores.

## Review copies of existing records

To reproduce the example, save [001.json](../cl1952_field_receipts/example/001.json), [002.json](../cl1952_field_receipts/example/002.json) and [003.json](../cl1952_field_receipts/example/003.json) beside the program.

```powershell
py -3 -I -S -B ready-edge.pyz review 001.json 002.json 003.json
py -3 -I -S -B ready-edge.pyz review 001.json 002.json 003.json --json
```

For a local review, substitute the actual filenames of **copies** of [strict Ready v3 drops](../cl1952_field_receipts/README.md) from one uninterrupted session and setup. Use the non-demo desk PAN records with the desk1, pause2 and react1 profiles. Keep the originals and the output private. The program prints relative readings and derived results, writes no files and saves no checkpoint.

- Supply simple names like `drop_01.json` in chronological order. Use letters, digits, dots, hyphens and underscores. Avoid paths, links and spaces. The tool rejects overlapping or reversed records, malformed receipts and mixed synthetic and unflagged inputs. It cannot authenticate the recorder or identify a change of mounting.
- Each run starts fresh. To carry learning, include every earlier file again in order. An interrupted recording can show valid earlier proposals while contributing no update. If a file fails validation the command exits without a report.
- `Shared` counts reads on which both the learner and its frozen counterpart proposed a pitch change, including a possible zero increment. `Changed vs frozen` counts reads where at least one of the three rounded pitch increments differed. A frozen learner still reacts to the current observations and receipts. Its cross-drop memory stays at the practiced prior.
- Ready v3 lacks the unoccupied exposure used for the CL1994 angle estimate. Local review uses the original missing-angle fallback of zero. The two sensitivity counts show how many proposals would have differed under separate assumed angles of −1.5° and +1.5°. Neither assumption estimates this camera's orientation.

## What the example measures

On the **second drop, read 22**, 700 ms after the first encoder reading, the shoulder proposal first changed. These are increments in nominal counts, about 0.088° each. The encoder change covers one following interval and can include motion already underway.

| Quantity | Shoulder lift | Elbow flex | Wrist flex |
|---|---:|---:|---:|
| Frozen proposal | 8 | 8 | 8 |
| After one completed drop | 3 | 8 | 8 |
| Logged issued change | 7 | 8 | 8 |
| Next measured change | 1 | 2 | 1 |

The [three examples](review.json) retain earlier public observations and use reconstructed requests, metadata and timing fields. They are synthetic compatibility tests. On the third drop the paired cue enabled proposals two reads before the logger activated. These reads count toward `shared_idle_reads` and excluded from the arm-response fit. The assumed −1.5° and +1.5° angles changed 40 and 36 of the 54 shared proposals respectively. The recordings cannot tell us what would have happened if either proposal had been sent.

The [replay](../../scripts/continual/ready_edge_replay.py) gives each player only current feedback, registered marks and earlier receipts. It hides the logged activation, request, checkpoint, vertical point, outcome and future observations. Each player then accepts the same actual issued target. If a proposed correction was not issued on a joint, its extra displacement is discarded on that joint. The [memory](../../scripts/continual/ready_edge_memory.py) uses a guarded optical turn and, when available, response estimates from changes in confirmed targets and measured pitch positions. An unchanged retained reference can still be followed by motion. For a separate assessment of response prediction see [CL2008](../cl2008_ready_mirror/README.md).

Memory advances only after the complete record passes the strict checks. A missing activation, missing supported turn, missing overlapping active receipt, optical hold, invalid exchange, timing fault or interruption prevents an update. A normal optical expiry can end proposals while leaving earlier evidence intact. A visual turn cannot rule out hand support or prove contact.

## Verification

[Protocol](PROTOCOL.md) · [Archive checks](summary.json) · [Demo results](demo.json) · [Build](../../scripts/continual/ready_edge_build.py) · [Tests](../../tests/test_ready_edge.py) · [SHA-256](files.sha256)

The build reissued the first 20 previously studied CL1992 steady histories on **both** published branches, including the second ten with changed optics. It converted each simulation to a strict numeric envelope, reusing [CL1972](../cl1972_ready_kit/README.md) for placeholder metadata and exchange clocks. All **14,400** proposals and engagement decisions matched. So did the original simulated commands and grades. The maximum absolute difference in the carried estimate was 4.44 × 10⁻¹⁶. All tested memory and coefficient differences were below 10⁻⁸. The scalar calculation preserves operation order because a tiny displacement remainder can change later braking by one count.

| Reused branch | Offers | Waits | Enabled motor reads | Updates | Archived powered returns |
|---|---:|---:|---:|---:|---:|
| Measured idle angle | 120 | 8 | 4,063 | 111 | 206 |
| Missing angle | 120 | 8 | 3,789 | 111 | 194 |

Each branch follows its own responsive simulation. The branch totals were already observed in CL1992. They are neither a fresh evaluation nor a test of the benefit of online learning. No alternate proposal is credited with the subsequent logged motion. Real records, Windows execution and physical performance remain untested.

From the repository root in the [CL1725 research environment](../cl1725_preparation_effect/README.md), run the following to verify the program, reports and source files. The builder checks the parent archive and its input pins, then compares generated bytes. `--record` creates only missing generated files in a development checkout.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 2 .venv/bin/python -m scripts.continual.ready_edge_build
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_ready_edge.py
sha256sum -c artifacts/cl2018_ready_edge/files.sha256
```

All 16 targeted tests passed on Linux. Production of the final archive took 24.01 parent-process CPU seconds and a separate byte-for-byte verification took 22.11. These figures exclude child processes, exploratory checks, earlier builds and tests.
