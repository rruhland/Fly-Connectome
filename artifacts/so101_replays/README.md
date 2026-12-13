# Watch the SO-101 in simulation

Open an MP4 below or use the download button in GitHub. Each video runs at normal speed, with a 0.8 second hold at the end of each segment. The large camera, the ball trail and the counters are spectator graphics. No overlay enters the controller. The small pictures are views from the camera locations used in play. There is no audio.

| Video | What to watch |
|---|---|
| [From table tennis to the first drop](transfer.mp4) | **Start here.** One player with a fixed left camera and a wrist camera. See the last 12 returns of a [six-game run with 56 returns](../tt1290_oblique_streaks/README.md). At 21.5 s the same player gets a new task with a 14% heavier ball, different contact and motor dynamics, and gusts. It earns [31 flights in 10 seconds](../tt1295_coupled_shift/README.md) starting with zero bounce trials. |
| [Online versus frozen](adaptation.mp4) | Two [matched releases](../tt2380_wrist_timing/README.md) with wrist-only sensing. Each starts fresh. Both respond to observations. Only the left controller updates tilt, gravity and rebound. AM gives 35 vs 9 flights and AP gives 38 vs 26. These are the two cases where the frozen controller dropped the ball. It reached 39 and 34 on the two other releases vs online 38 and 35. |
| [Standard rally](standard.mp4) | Opening 16 seconds of the [verified uninterrupted 340](../tt905_confirmation/VERIFIED.md), starting with the playable feed. Two external cameras. The video ends while the rally is still in progress. |
| [External plus wrist](hybrid.mp4) | A [lateral assignment](../tt1054_wrist_streaks/README.md) with eight legal returns. Watch how quickly the gripper view rotates. This earlier 57° assembly differs from the corrected mount in the transfer clip. |
| [Rapid changes](rapid.mp4) | Three complete points against the [TT2260 opponent](../tt2280_fresh_switch/README.md) from TT2290. Side, speed, angle and depth change sharply. Includes misses and a rim fault. Each point starts a new count. |
| [Wrist only](wrist.mp4) | A [three-return game](../tt2250_wrist_table/README.md) and a [separate 35-flight first drop](../tt2380_wrist_timing/README.md) on the corrected 134° assembly. The two clips illustrate the same camera geometry in two tasks. Use the first video above for the continuous memory handoff. |

The task change, starting pose, and bounce control law are supplied. The player reuses table-derived knowledge and adapts during the first release. Earlier experiments informed the controller design. These simulations do not show independent invention of a skill, operation on real hardware or a unique advantage over simple timing compensation. In the linked example the frozen control also survived ten seconds.

## Reproduce the videos

From the project root, use the research virtual environment, MuJoCo EGL, FFmpeg with libx264 and Open Sans. Allow about 8 GB of temporary space. In this example the worker uses logical CPU 1. Use an available core on your system. The large temporary arrays stay outside Git.

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
capture_dir=$(mktemp -d)
for run in standard hybrid rapid3 rapid6 rapid1 wrist AM-table AM-frozen AP-table AP-frozen linked
do
    .venv/bin/python -m scripts.experimental.so101_replay_capture "$capture_dir" 1 "$run" || break
done
.venv/bin/python -m scripts.experimental.so101_replay_films "$capture_dir"
.venv/bin/python -m pytest -q tests/test_so101_replays.py
```

[Capture](../../scripts/experimental/so101_replay_capture.py) checks native events against the recorded trajectories. Standard and rapid views are reconstructed from simulated camera poses. Their original games used optimized image processing, so the side views have no pixel equality claim. The other examples check original image digests. The linked replay also checks all player commands and both saved checkpoints, including identical state at the task boundary. [Composition](../../scripts/experimental/so101_replay_films.py) uses only verified captures. The JSON beside each movie records source and output hashes, counts, duration in frames and checks performed. Video encoding can change hashes across platforms.

## Offline viewing

Open `index.html` in a browser alongside the six MP4s. To package a self-contained copy with no network dependency, run the following from this folder.

```bash
python - <<'PY'
from pathlib import Path
from base64 import b64encode
page = Path('index.html').read_text()
for video in Path('.').glob('*.mp4'):
    page = page.replace("'" + video.name + "'", "'data:video/mp4;base64," + b64encode(video.read_bytes()).decode() + "'")
Path('/tmp/SO101-replays.html').write_text(page)
PY
```
