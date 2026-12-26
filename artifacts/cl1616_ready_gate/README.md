# CL1616 · Would Ready have seen the drop before the first command?

[Protocol](PROTOCOL.md) · [Fixed-camera control](CONTROL.md) · [Image observer](../../scripts/continual/ready_gate.py) · [Active simulation](../../scripts/continual/ready_gate_play.py) · [Independent checks](../../scripts/continual/ready_gate_score.py) · [Histories and source hashes](results.json) · [Summary](summary.json) · [Tests](../../tests/test_ready_gate.py)

**The public Ready detector signaled release in time on 8 of 16 simulated drops. It also signaled on 2 of 8 held descents.** Both false cues were the same held descent under two exposure clocks. The existing research guard kept the arm from acting on every held case. Keep that guard. An earlier signal from Ready alone would be insufficient grounds for motion.

## What happened on each setup

The entries give the Ready cue time relative to the first research command. Each row combines both [CL1514 clocks](../cl1514_setup_lesson/ACTIVE.md) on one setup. A missing cue means none through that read. On held descents the research motor never activated. Seven observed camera reference changes on drops ended the comparison at the first interruption. An eighth missing cue occurred without a reference change.

| Room | First drop | Second drop | Held descent | Baseline powered hits with timely cue / total |
|---|---|---|---|---:|
| 0 | Both missing | Both missing | Both interrupted | 0 / 2 |
| 1 | Both 33 ms early | 67 and 33 ms early | Both interrupted | 0 / 0 |
| 2 | Both missing | Both missing | Both interrupted | 0 / 2 |
| 3 | Both on the same read | Both 33 ms early | Both false cues | 8 / 8 |

The research motor started 133 or 167 ms after the simulated start of descent. Both clocks covered the same four of eight distinct releases. Six cues came early, two on that first command read. All eight covered powered hits were in one room. Count consecutive hits from contact two with upward tool speed above 50 mm/s and rise at least 45 mm. These are original outcomes grouped by evidence available before motion. No alternative motor was run, so the uncovered four hits cannot be called losses.

**Where a drop disappeared.** The observer acquired a blade on all 24 offers. On 142001 with locked exposures it took until +33 ms, a camera reference change followed at +67 ms and the research motor started at +133 ms. On 142020 with uniform exposures the ball had already locked at −133 ms. The last two side images at reads +100 and +133 ms both contained a raw face and ball, but neither registered into the held reference. The hardware supervisor can look for a new reference while waiting. This study ends the comparison on a change and does not test rearming.

**Where a held ball looked released.** On 142036 the two cameras established a pause at −100 ms. The table cue came at +100 ms from the first of two side frames in that batch. The rendered [fingers moved down with the ball](../../scripts/continual/flexible_desk.py) at 0.6 m/s over a 10 cm descent. The grip check ran without a veto. The other six held comparisons all ended on changes to the camera reference. Their silence cannot be credited to hand rejection.

After the first room exposed reference changes, the [diagnostic control](CONTROL.md) assumed a fixed, stable side camera on the same pixels. This bypassed registration and the textureless-scene motion check for observation only. It produced timely cues on 16/16 drops and false cues on **8/8 held descents**. All eight held cues included a grip comparison and none a grip veto. Improving registration alone could expose more false starts. Before considering any motor change, test hand attachment on stable scenes against both genuine releases and fast carried descents, retaining the separate research permission.

## What actually ran

The [CL1442](../cl1442_renew_motion/README.md) online motor and its original gate drove the simulation. The observer was independent of all commands. The two views were rendered from each new movement, with the existing wrist orientation, MJPG, exposure integration and irregular delivery. The observer received only newly delivered images, stamps and the consuming read time. It repeated the orange detection on pixels before the simulator's empirical radius adjustment. All 1,800 five-axis references matched. Serialized records including all activations, camera detections, encoder histories, responses and contacts were byte-identical to the earlier CL1514 records. Exposure schedules matched separately.

The observer reads 19 named pure modules from the pinned [public Git tree](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91) in memory. It uses Relight registration, the stationary blade test on the last four frames, the [DeskFrames](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/desk.py) wrist pairing, [GuardedGrip](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_grip7.py), and two startup exchanges. Every offer starts with a fresh reference and the initial edge setting. The primary histories contain 439 reads through cue, interruption or research onset, including 53 empty side batches and ten batches of two. No later cue contributes to the comparison.

These are synthetic scenes and simplified fingers. The first half-second contains the held ball, with no separate camera preview before that interval. The observer uses delivery on a read in place of measured processing completion. It omits color search, scene reacquisition, changing edge settings, the physical motor and other supervisor checks. The experiment measures agreement on reused development offers. It establishes no physical false-start rate, benefit from learning or permission to operate an arm.

## Verification

From the repository root use the public Git object above and the CL1514 simulation environment. The run used Python 3.12.14, NumPy 2.5.4, OpenCV 4.12.0 and Node 24.19.0. The first command checks stored evidence without rendering. The last command renders again in memory and checks all records and hashes, excluding timing costs. Without `--verify` generation creates a new result and refuses to overwrite it.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m scripts.continual.ready_gate_score
.venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_ready_gate.py
.venv/bin/python -B -m scripts.continual.ready_gate_play --verify
```

Generation used 139.33 CPU seconds. Fresh reruns of rooms 0 and 3 on both clocks reproduced all four panel records in 70.16 CPU seconds. The initial single-room check used about 14 Python CPU seconds plus Node. Five tests passed with OpenCV available. No hardware, private recording or launcher was used.
