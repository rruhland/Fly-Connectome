# SO-101 paddle bouncing on this machine

## Live cameras and read-only joint monitor

Run `./Start-Bouncing.ps1` in PowerShell or open [Ball monitor](http://127.0.0.1:8788/).
The launcher reuses the running local server. To rebuild the Windows environment,
install `python -m pip install -e ".[real-bouncing,table-tennis,test,data]"`.

1. In the existing LeLab Follower control tab, stop camera previews so the two USB
   cameras are free. Leave the arm controls alone. The monitor uses the saved
   Tabletop View and Arm View camera indices and rotations. Check the labels on
   screen after unplugging or reordering cameras.
2. Choose **Start cameras**. **Ball tracking** toggles the marker and recent
   path independently. Choose orange or white. **Stop cameras** releases the USB
   streams so LeLab can use them again. Closing the monitor also stops capture
   after the last request expires. One monitor tab is intended at a time.
3. To see live joint angles, use **Agent control → Agent connection details**
   in the active LeLab tab. Enter the session owner in **Link telemetry**.
   The key stays in memory for the current page. Unlinking or reloading clears it.
   Leave agent control disabled. The monitor only polls LeLab's status endpoint.
   It never sends heartbeats, requests a lease, changes torque or stages a route.
4. With a stationary ball in view, use **Save held ball**. Repeat without the
   ball using **Save empty scene**. The monitor saves private RGB pairs under
   `runs/visibility/{held,empty}/` as external-first NumPy arrays. For these
   files run `python -m scripts.continual.view_margin runs/visibility` in WSL.
   The separate LeLab JPEG importer below is for previously exported packets.

The [live tracker](scripts/bouncing/cameras.py) uses color and circularity.
Each candidate is a pixel center and radius. The path resets on loss. Read skew
measures host arrival times, not exposure timestamps. The two cameras delivered
about 20 fps at 640 × 480 even when the driver reported 30. This check does not
provide 3D registration, a measured impact deadline or continuous ball tracking
through occlusion.

### Motor interface

[MotorBridge](scripts/bouncing/bridge.py) accepts a five-axis issued increment
and the learner's radian stride for a single step from rest. Output defaults off.
The web service only instantiates `Monitor` and exposes no motor commands.
The separate command adapter requires a healthy, aligned, already holding LeLab
session. It takes fresh feedback and submits direct joint waypoints through
LeLab's existing asynchronous route certification and Apply protocol, preserving
the gripper, applied caps and Cancel/hold. It rejects expired proposals and
unrelated plans. LeLab remains the only serial owner. The adapter has been
tested with a simulated transport only. It is not a continuous 60 Hz servo loop.
The camera markers never trigger motion. Connecting the learner to physical
feedback still requires the registration and timing work below.

## Offline checks

Start from the root of the `real-bouncing` worktree. Both commands are offline.
They leave the LeLab service, cameras, servo bus and archived studies untouched.

```powershell
.\.venv\Scripts\python -m scripts.continual.real_bouncing
.\.venv\Scripts\python -m scripts.so101_local profile
```

## What should reproduce

[CL694](artifacts/cl694_encounter_repeat/README.md) starts each drop with no drop practice.
The [local replay](scripts/continual/real_bouncing.py) rebuilds the joint memory from
the practice prior and 22 recorded movements in eight CL651 games. It uses the
[CL683](scripts/continual/held_transfer.py) pooled weighting. It checks the number of
motor updates at every request and the end of every game. The original full table
reissue stopped locally at the exact clock comparison in `reply_value.examples`.
This path uses recorded table actions and does not verify the original table decisions.

The original drop auditor reissues each five-joint command from the archived
optical and encoder history. The simulator events are for scoring only.
These are replays of simulated observations, without new rendering or training.

| Starting motor | Flights on four first drops | Verified ticks |
| --- | --- | ---: |
| Table memory with updates | 8, 9, 8, 13 | 957 |
| Same motor frozen | 7, 4, 8, 12 | 793 |
| Cold inverse with updates | 4, 7, 5, 5 | 793 |

Visual learning stays on in all three. The controller still relies on a supplied
alignment, encounter plane and table response. The cloud wrist profile was private.
The local LeLab camera file has a different file hash. Do not overwrite the
pinned artifacts to try a local camera. Use separate output under ignored `runs/`.

## First physical preparation

1. Check the saved LeLab files with `profile`. It reads the sibling
   `../SO-101-Sandbox` by default. Use `--sandbox PATH` for another checkout.
   These files describe a configuration, not connected devices. A different
   wrist alignment ID means the saved camera profile and current alignment
   have different provenance. Verify the mount, directions and registration.
2. Follow the [physical trial plan](artifacts/so101_first_drop/REAL_TRIAL.md)
   for stationary held-ball and empty scenes. With the assembly supported and
   unpowered, check the release region, paddle center and edges. Use a separate
   sample directory for each saved LeLab observation. Keep these files private.

```text
runs/visibility/
  held/001/observation.json
  held/001/camera-0.jpg
  held/001/camera-1.jpg
  empty/001/observation.json
  empty/001/camera-0.jpg
  empty/001/camera-1.jpg
```

The [file adapter](scripts/so101_local.py) reads the format saved by
`SO-101-Sandbox/scripts/agent_control.py` and uses labels to put Tabletop View
first and Arm View second. Override with `--external` and `--wrist`. Each image
must be 640×480. The existing white-ball detector compiles a Linux shared library.
Run this from PowerShell in the project directory.

```powershell
wsl -d Ubuntu-24.04 --exec bash -lc 'source ~/.venvs/fly-connectome-real-bouncing/bin/activate && python -m scripts.so101_local views runs/visibility'
```

Inspect the reported sample indices in each list. Check that each candidate really
is the ball. The timestamp difference is based on browser capture metadata.
It cannot establish exposure synchronization or latency. These static samples
cannot be used as the learner's moving stereo stream.

## Before a powered drop

- Register both cameras and the paddle face in the same frame. Measure the
  attachment, payload, grip, clearance, encoder mapping and fixed-camera pose.
- Record a disconnected fall and measure exposure times, paired detections,
  encoder timestamps, processing delay and bus time. CL694 assumes a 60 Hz
  schedule with a wrist exposure between successive 30 Hz external frames.
  Its reported motor p99 reached 29.17 ms against 16.67 ms per cycle.
- Rehearse proposed commands against recordings before enabling motor output.
  Keep LeLab as the single bus owner and retain its calibrated travel,
  collision checks, thermal and fault handling, communication-loss stop and
  Cancel/hold. The five motor outputs are normalized simulated actions.
  Never send them as raw servo positions or LeLab angle deltas.
- For later comparisons, hold release conditions and camera processing fixed
  across online, frozen and cold starts. Track first contact, qualified flights,
  missed detections and late commands separately.

## Rebuilding the environments

The local Windows environment uses Python 3.12 with CPU Torch and MuJoCo 3.17.0.
Install from the project with `python -m pip install -e ".[data,test,table-tennis]"`.
Use `$env:MUJOCO_GL = "glfw"` before importing older studies on Windows.
For WSL use Python 3.12, a C++17 compiler and the same project with the
`test,table-tennis` extras. Install CPU Torch first. Use LF checkouts for the
archived byte hashes. For a focused check in the activated WSL environment run
`python -m pytest -q tests/test_real_bouncing.py tests/test_view_margin.py`.
