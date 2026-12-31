# CL2008 · Watch a virtual SO-101 learn the motion of the real one

Download [motion.html](motion.html) and open that file in a browser. Select a drop and a joint. Scrub along the graph to compare recorded motion in black, the table-tennis prior in orange and the learner in green. Everything runs locally with no network access.

The 18 attempts are the earlier public Desk 65 recordings. Both simulations receive the same confirmed joint targets and times. Neither sees the subsequent measured motion during that drop. The learned model incorporates observations from completed intervals before starting the next attempt. It reduced mean position error by 37% across the 395 comparisons. See [CL2003](../cl2003_body_mirror/README.md) for transfer controls and caveats. The simple fitted delay alone explains much of the improvement. Each nominal count represents about 0.088°. The simulation is still sometimes wrong by 20 counts.

This shows when the encoders followed an issued change. It cannot identify the ball, prove that a paddle made contact or certify a stopped arm. It has no motor, launcher, physical-profile or device interface.

## Try the offline tool

Copy [motion-mirror.pyz](motion-mirror.pyz) to a separate private folder. Use standard Python 3.10 or newer. On Windows run the following. Use `python3` in place of `py -3` on Linux or macOS.

```powershell
py -3 -I -S -B motion-mirror.pyz demo
py -3 -I -S -B motion-mirror.pyz demo --html example.html
```

Expect fixed 3.91, delay 2.76 and learned 2.46. Run this on explicit **copies** of existing [Ready v3 records](../cl1952_field_receipts/README.md) using actual file names in chronological order.

```powershell
py -3 -I -S -B motion-mirror.pyz review drop1.json drop2.json drop3.json --html private.html
```

- Use the numbered non-demo, desk PAN, pause2, react1 files from one setup and one uninterrupted clock in [the existing Ready run folder](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing). The tool validates records and order. It cannot establish that the device and mount stayed unchanged. No photos or physical test are needed. It accepts the [three synthetic examples](../cl1952_field_receipts/example) separately.
- Each command starts from the same trained prior. Provide the full desired history in order to keep learning. Replaying the same files reproduces the same memory. Files supplied in reverse order, duplicates and inconsistent records return an error. There is no checkpoint or network write. Only `--html` writes a file. Choose a new name. Keep that report private as it contains relative joint traces. `--json` prints aggregate and per-attempt errors without individual readings.
- Only a valid measured interval after activation can score. Pair an acknowledged target with the next encoder reading, including terminal feedback. Ignore unmeasured commands. A forecast targets the next nominal 30 Hz interval. A later acknowledgment misses that forecast and prevents learning from that record. Valid prefixes of interrupted records remain visible but leave no memory. In contrast the public demonstration matches CL2003 by deliberately including every available chronological interval in the research archive.
- The [Ready kit](../cl1972_ready_kit/README.md) compares alternative proposals. This motion tool compares responses to targets the arm actually received. Neither tool issues a movement.

## Reproduce

[Protocol](PROTOCOL.md) · [Checks and demo scores](summary.json) · [Strict synthetic review](review.json) · [Source](../../scripts/continual/ready_mirror.py) · [Tests](../../tests/test_ready_mirror.py) · [SHA-256](files.sha256)

From the research checkout with CL2003 inputs and the [CL1725 environment](../cl1725_preparation_effect/README.md), run the following. The build verifies the shipped archive and report byte for byte. `--record` writes missing outputs. The public chronological replay, disconnected report and synthetic log reader were tested on Linux. New physical logs and Windows remain untested.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.ready_mirror_build
taskset -c 0 .venv/bin/python -m pytest -q tests/test_ready_mirror.py
```
