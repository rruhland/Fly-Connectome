# CL2145 · Practice arm

[Download the single HTML file](practice-arm.html) using **Download raw file** and open it in a current desktop browser. All data and simulation code are inside. Start with the public example. There is no server, installation or connection to your robot.

## Try it

1. Press Play. The first higher simulated drop contains two powered bounces. The table below the court shows all 64 attempts, including the ones that missed. Choose **Ordinary** to see the smaller initial rebound.
2. Toggle **Table prior** and **All recordings**. Each setting reruns 192 closed-loop simulations. The movement now depends on the learned response of the arm. Watch how far the paddle travels over the shaded half second after the target stops changing.
3. Choose a numbered grid cell to inspect any attempt. Green counts mean consecutive powered bounces, gray zero includes a wait. Choose Carry, Reset or Off to compare how the same body responds with and without updates from earlier visual motion. The counter starts at contact two. Click a time to inspect an impact. **Last recording** in Joint response shows the measured and predicted arm readings in the last included recording, independently of the simulated drop.
4. Optionally, open or drop **local copies** of numbered Ready v3 JSONs from one session. No video. Numeric sorting is automatic. Maximum 32 files, 32 MiB each and 64 MiB combined. The page will explain interruptions and skips in the disclosure under the chart. A rejected batch returns to the public example. Use example clears the imported session. Nothing is saved or transmitted by the app. The [three synthetic copies](../cl1952_field_receipts/example) are a test with two eligible histories and 111 intervals.

## What changes

[CL2143](../cl2143_personal_court/README.md) describes the [arm forecast and practice court](../../scripts/continual/personal_court143.js). [CL2144](../cl2144_ready_path/README.md) verifies the [strict reader](../../scripts/continual/ready_path144.js). The forecast uses past arm movement, including previous table experience. Each recording is scored before being learned. Every new simulated body uses the response after the selected number of eligible recordings. The acquired bounce motor also had simulated practice on this skill.

The apparent view is a diagram. The five joint readings drive the pitch linkage projected into the vertical side plane. The paddle pose and ball center come from the integrated court. The score below the replay is the outcome of the whole selected simulation. The motion trace and playback cursor can be scrubbed through the entire active window and the hold. Aggregate holding travel is the median path in 3D among active attempts. Individual rows show the path for that one drop. A waiting controller does not activate.

The optical model uses approximate side marks with delayed and missed observations. It cannot reproduce dual camera pixels, prove that a hand is clear, select a physical drop height or certify stopping motion or real contact. It does not mark any recording as a successful bounce. Imported histories can be out of distribution even if they pass the format checks.

## Validation

The [movie observer](../../scripts/continual/practice_arm145.cpp) re-integrates issued references separately. The [audit](../../scripts/continual/practice_arm145.cjs) compared all 1,152 attempts against the verified WebAssembly module, including exact action, score, body, optical memory, contacts and hold metrics. All 4,597 contact times and 58,231 overlapping read boundaries matched. Holding travel agreed within 2 × 10⁻¹⁴ mm across 1,287,418 animation samples. These are software checks.

The cloud browser prohibits navigation to local file URLs. The test passed the complete page bytes to Chromium 154.0.8037.57 in a disconnected context. Keyboard, chart switches, playback, seeking, drop and file selection, five bad batches, clearing and six widths all passed with no external requests. This does not exercise your browser's download or file access settings. Tests use the checked-in file. Regenerating additionally requires Zig 0.14.1, Node 24 with Playwright and Chromium at /usr/bin/chromium or specified by CHROMIUM. The summary reports Python and Node process CPU only.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/practice_arm145.py) · [Tests](../../tests/test_practice_arm145.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.practice_arm145 build pack audit
.venv/bin/python -m pytest -q tests/test_practice_arm145.py
```
