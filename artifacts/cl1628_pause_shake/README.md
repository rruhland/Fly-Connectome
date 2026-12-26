# CL1628 · What changed when the external camera stopped shaking?

[Protocol](PROTOCOL.md) · [Roster completion](COMPLETION.md) · [Registration](../../scripts/continual/pause_shake.py) · [Matched images](../../scripts/continual/pause_shake_images.py) · [Extra pairs](../../scripts/continual/pause_shake_extra.py) · [Checks](../../scripts/continual/pause_shake_score.py) · [Results](results.json) · [Tests](../../tests/test_pause_shake.py)

**Removing the shake raised timely bilateral cues from one to five, with two more false cues overall.** Passive registration of the moving images reproduced all 44 stationary bilateral decision times, including absences. Reject the change for operation. A better aligned camera also recovered convincing images of an object still being held or replaced.

The first four [CL1626](../cl1626_pause_match/PROTOCOL.md) rooms had twelve timely bilateral cues. The last four had one. Here only the last four rooms were tested, with identical camera settings, grip, lighting and eleven offers per room. Removing just the image translation recovered four of those eleven missing timely cues. That leaves a gap of seven relative to the first four rooms. Reusing these settings cannot establish performance in an unfamiliar room.

## Signals by observation method

Counts include sixteen genuine releases and 28 negative cases. Premature indications before a later release are false. Late means at or after the nominal plane. Median lead uses timely indications only. All observations are simulated. No command was issued.

| Observer and camera | Timely | Late | False | Silent | Median lead |
|---|---:|---:|---:|---:|---:|
| Ready, either camera condition | 12 | 0 | 31 | 1 | 59.9 ms |
| Research, shaken | 1 | 5 | 2 | 36 | 1.5 ms |
| Research, stationary | 2 | 5 | 2 | 35 | 2.2 ms |
| CL1625, shaken | 1 | 0 | 4 | 39 | 43.4 ms |
| CL1626 bilateral, shaken | 1 | 0 | 3 | 40 | 43.4 ms |
| CL1626 bilateral, stationary | 5 | 4 | 5 | 30 | 41.4 ms |
| CL1626 bilateral, registered shaken images | 5 | 4 | 5 | 30 | 41.4 ms |
| CL1626 bilateral, registered stationary images | 5 | 4 | 5 | 30 | 41.4 ms |

- Timely gains were the ordinary, withdrawing and nudged releases in 162605 and the ordinary release in 162607. No timely signal was lost. Stationary coverage was two of four ordinary drops, one of four withdrawals and two of four nudged releases. No timely delayed release.
- New false indications occurred on the 30 mm replacement in 162604, and on both hidden support and the 30 mm replacement in 162605. The 162606 replacement stopped triggering. The near substitution in 162604 and 30 mm replacement in 162607 continued to trigger.
- The stationary and registered-shake histories agreed on each CL1625 and bilateral time, even though the underlying Ready time differed on two histories and the separate research time on one. Neither of these latter two observers received registered images.

**Co-occurrence alone cannot support movement.** The separate research and bilateral indications never both arrived in time in any condition. In shaken images one wrong indication coincided across the two checks. Stationary or registered images yielded two late and two wrong co-occurrences. These are only the later times on histories with both observations. For the four delayed releases the first Ready signal was at 100–133 ms, before the actual 480 ms release. Two shaken and three stationary cases acquired another research lock before a later research indication. The early cues were stale. All four failed bilateral corroboration.

## Matching the images

The four room batches and [remaining pairs](completion.json.gz) cover rooms [4](room-4.json.gz), [5](room-5.json.gz), [6](room-6.json.gz) and [7](room-7.json.gz). A bounded CL853 cache checked the optical inputs and reused the same 2,422 decoded side and wrist images immediately before overlays. The stationary run removed only CL1626's instance-level translation. The underlying distractor logic stayed in force. Every shaken replay matched its original sequence, apart from CPU timings. Each pair had the same stationary prefix, launch, deadlines and delivery times. Original observation buffers, research decisions and Ready histories are retained with the new observations.

The side observer matched eight peripheral regions to the first delivered grayscale image. Keep sufficiently textured windows with normalized correlation at least .85, refine each maximum with a local parabola, and require three estimates within .75 pixels of the median. Use the median of those estimates, leave tiny or unknown corrections alone, then redetect the ball and run the existing pause and flight checks. The estimator receives only pixels in delivery order. The known simulated shift is used afterward for scoring.

Across 610 side frames after the perturbation could start, the median translation error was .023 pixels, 95th percentile .061 and worst .083. All 610 stationary estimates were zero and all corrected stationary features matched their original values. No estimate was missing. This is a post-decode translation on a textured wall. The test does not cover actual changes in camera pose, blur during exposure, depth-dependent image motion or motor safety.

## Reproduction

Use the CL1626 Python and OpenCV environment with the pinned public Git object. The first command checks the archived observations and regenerates the scores. The final two commands rerender the four room batches and the six remaining pairs. Original generation used a CPU stopping rule. The verification commands use the stored coverage for each full room batch.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m scripts.continual.pause_shake_score
.venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_pause_shake.py
for g in 4 5 6 7; do .venv/bin/python -B -m scripts.continual.pause_shake_extra --verify-room "$g"; done
.venv/bin/python -B -m scripts.continual.pause_shake_extra
```

Generation took 204.87 CPU seconds for 38 pairs and 28.48 seconds for the last six. Five tests passed, including regrading every stored pair, checking the original shaken histories, and verifying the registration on synthetic translations and an uninformative frame.
