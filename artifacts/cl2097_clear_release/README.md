# CL2097 · The cost of waiting for independent release evidence

**Keep watching while the arm waits. Do not treat a camera cue or a button as clearance.** On 16 simulated two-camera drops, an independent signal at +200 ms left six opening returns versus nine with ordinary descent. Replacing descent with an early departure message left one. A mistaken message still allowed all eight carried balls through. No physical release system, human reaction time or safety function was measured here.

[Standalone reviewer](clear-release.pyz) · [Demo numbers](demo.json) · [Protocol](PROTOCOL.md) · [Results](summary.json) · [Every offer](offers.json) · [Tests](../../tests/test_clear_release97.py)

## See what the operator could review

Download the one Python program. With Python 3.10 or newer in that folder, run the following command. Use `python3` in place of `py -3` on Linux or macOS. Use a new page name each time.

```powershell
py -3 -I -S -B clear-release.pyz demo --page demo.html
```

Open the generated **demo.html** locally. The example is synthetic. Step with the arrow keys. The views advance on their own host stamps. **Last hold** and **First gap** annotate the current image in each view. Leave a mark unset if occlusion or blur makes it unclear. The page compares the selected images with the recorded activation and write times. Marks stay in memory until reload.

At activation in this example the latest tabletop and wrist images were stamped 10.8 and 21.8 ms earlier. Look at how differently the two views show the fingers. The first changed write has a pre-write stamp of +4.94 ms and acknowledgment at +11.69 ms. The first subsequent encoder difference is at +66.97 ms. None of those times identifies a physical release. Two of the 18 wrist frames lack a matching wrist observation in the recorded read history.

### Existing copies only

For a local review, use a **copy** of an activated non-demo desk PAN Ready v3 JSON file and, if available, its existing same-name clip archive. Keep the files and any generated pages together in a private local folder. The page contains copies of the images. There is no network dependency. Only the explicit `--page` option creates a file. No device, player, motor checkpoint or launcher is needed.

```powershell
py -3 -I -S -B clear-release.pyz review drop.json
py -3 -I -S -B clear-release.pyz review drop.json --clip drop.zip --page local.html
```

* Supply plain filenames. The [strict reader](../../scripts/continual/field_receipts.py) checks acknowledgments, recorded changes, camera completion and consuming reads. This is an audit of the logged commands. It cannot measure the effect of another controller.
* [Optional clips](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/drop_clips.py) must have the same exact activation time and at least one exact linked side stamp. Images are recompressed. A displayed image can have arrived before processing finished. **Read** reports the first command exchange with that exact logged frame. A frame without an exchange link stays unlinked. The program never re-pairs detections or rotates the wrist image again. The first encoder difference uses a half nominal count on any of the five arm axes relative to activation, excluding substituted or invalid feedback. It does not identify the cause.
* An independent record of **delivery** of a release and clearance message, if one already exists, can be compared with `--received` followed by its original numeric time in seconds on the **same host clock**. This is an external assertion. Native files lack this field. Do not substitute wall time, a camera stamp or the trigger. The report shows when the next recorded status read could have seen that message. Add `--json` for numeric output.
* Neither a visible gap nor the absence of a hand in frame proves the path is clear. A message can be wrong. An image stamped after a write might have been exposed before it. Missing or overlapping waits preclude a rate per offered drop. The program has **no go decision** and cannot establish readiness, safety, contact or powered return. It never starts a rehearsal or a trial.

## What changed in the simulated arm

Reuse [CL2092](../cl2092_ready_clock/README.md) with the same eight historical offers under eight inferred desk models. Render the first two as 640 × 480 MJPG pairs. Preserve prior lock, completed camera batches, actual consuming reads, interruptions, the three-axis pitch motor, issued references, learning, moving face and 500 ms of continued response. Different simulated rooms reuse historical release conditions. This is development evidence. No new start or training.

1. **Ordinary** reproduces every original numeric record and physical trajectory hash. The evaluator supplies the independent bit at release in this control only to check exact equivalence. It never advances an ordinary cue.
2. **Late** keeps tracking while the message is absent. Hold the original reference and continue the waiting cadence. Start only on a fresh tracked observation after both a paired descent and an external bit at +200 ms. A pre-event descent can remain tracked. An expired track cannot restart. Recompute the current movement from the new observation and actual reference. No early proposal is queued.
3. **Remote** removes fingers, assuming an invisible apparatus and unchanged ball physics. An independent +20 ms signal and ordinary paired descent are both required. This is an optimistic hypothetical separation between hand and release location. The projected camera already omits fingers.
4. **Departure** uses the same hypothetical remote view and bit. The bit can substitute for descent after a stationary lock on a fresh paired frame. Freeze only between-offer adaptation in a matched arm. Neither signal source nor latency is supplied by the existing hardware. The policy sees only its own observations, event arrival and receipt history. No future deadline is supplied.

Messages delivered at +100, +150, +200 or +250 ms could have been present at 59, 8, 0 or 0 of the 59 original projected activations and 15, 2, 0 or 0 of the 15 rendered activations. This is a budget from **actual simulated release** to the sampled activation read. It is not a measured response time for a person or a bound on all possible workflows.

### Every offer counts

The first physical hit is scored separately. **Opening** follows CL2092 and starts at hit **two**. Each consecutive powered contact requires upward blade speed over 50 mm/s and simultaneous ball rise and moving-face separation of at least 45 mm before expiry. No arm in the main experiment powered hit one or reached four or eight consecutive returns. Medians for blade speed at first impact include waits. Activation times condition on activation.

| Input | Condition | Activated | Median start, ms | Encoder change before hit one | Median speed at hit one, mm/s | Opening / pair / triple | Updates |
|---|---|---:|---:|---:|---:|---:|---:|
| Projected 64 | Ordinary or remote | 59 | 140 | 17 | −5 | 44 / 11 / 4 | 43 |
| | Late | 59 | 219 | 0 | 0 | 39 / 9 / 0 | 43 |
| | Departure | 60 | 39 | 60 | −114 | 22 / 1 / 0 | 44 |
| | Departure frozen | 60 | 39 | 60 | −150 | 23 / 2 / 0 | 0 |
| MJPG 16 | Ordinary or remote | 15 | 134 | 4 | −8 | 9 / 0 / 0 | 11 |
| | Late | 15 | 219 | 0 | 0 | 6 / 0 / 0 | 11 |
| | Departure | 15 | 34 | 15 | −83 | 1 / 0 / 0 | 11 |
| | Departure frozen | 15 | 34 | 15 | −145 | 1 / 0 / 0 | 0 |

* Giving the same motor more time brought its initial dip forward. On MJPG every active departure moved before hit one, but the blade was going down at the median. Eight earlier opening wins disappeared. Zero gains. Projected departures gained one opening and lost 23 vs remote. Stop here. Earlier evidence would require a different learned first movement.
* Late still had a median 129 ms from the first sampled encoder difference to the second physical impact across 15 rendered offers with both events. All 15 ordinary acknowledgments of changed targets preceded hit one versus zero late. Ordinary had four measured changes before hit one vs zero late. The delay lost three openings and gained none. Both retained two openings on the first offers of the two rooms. Projected late gained four pairs and lost six, net −4 without the most favorable room. The four lost triples came from one room.
* Acknowledgment, the first simulated half-count crossing and the first sampled encoder difference describe different events. No estimate of arm motion is substituted for a measurement. Timings of physical contacts in [offers.json](offers.json) use continuous simulated response sampled through the scoring horizon and subsequent hold, including contacts after activity. The power score ends at expiry.

### The test signal is doing essential work

Hold the simulated arm still throughout. Score only the first proposed activation. Stop each erroneous path before any active issue or update.

| Scene, eight each | Missing signal, both rules | Wrong +20 ms signal with paired descent | Wrong +200 ms signal with paired descent | Wrong +20 ms signal substituting for descent |
|---|---:|---:|---:|---:|
| Held still | 0 | 0 | 0 | 8 |
| Moving in closed fingers | 0 | 8 | 8 | 8 |
| Stationary invisible support, simulating a jam | 0 | 0 | 0 | 8 |

The missing-message result follows directly from the logic. It does not estimate how often a person or release mechanism would be wrong. The jam assumes an invisible support and a motionless ball. The full rendered waiting record is observed for every scene. The evaluator disallows movement on negatives. No motor learns from them.

A hands-free release arrangement with independently verified isolation and departure could in principle preserve the time for paired descent. These data cover only the optimistic optical case. A failed release, visible mechanism, altered spin, different clearance volume and actual interlocks all require separate engineering and evidence. No such fixture, sensor or automatic permission exists in this study.

### Movement through the hold

These are offer means, including waits. Evaluate issued and simulated positions at the common 30 Hz grid over two seconds with all five axes. Pan and roll remain stationary. Jerk divided by speed has units s⁻². Held travel sums Euclidean differences in nominal counts over 500 ms after expiry.

| Camera and rule | Issued / measured rapid turns per s | Issued / measured jerk per speed | Measured speed, rad/s | Mean / max held travel |
|---|---:|---:|---:|---:|
| Projected ordinary | 6.43 / 4.59 | 690 / 525 | .178 | 7.84 / 33.33 |
| Projected late | 6.14 / 4.08 | 732 / 570 | .155 | 8.46 / 27.09 |
| Projected departure | 5.25 / 3.20 | 676 / 465 | .186 | 9.84 / 28.54 |
| MJPG ordinary | 6.59 / 4.47 | 745 / 538 | .179 | 5.49 / 28.82 |
| MJPG remote | 6.59 / 4.50 | 746 / 538 | .179 | 5.69 / 28.82 |
| MJPG late | 5.81 / 3.63 | 682 / 577 | .153 | 9.90 / 29.17 |
| MJPG departure | 5.03 / 2.78 | 713 / 481 | .179 | 8.69 / 28.72 |

The late condition was slower, measured jerk per speed rose and the hold moved farther on average. A reduction in rapid turns alone does not make it smoother.

### Did the delayed arm benefit from continual updates?

[After the original comparison](FOLLOWUP.md), repeat the missing learning control for Late. Freeze between-offer memory only. The first offers were identical. After those, measured positions diverged after a changed issue on identical observations for 51 of 56 projected offers and 13 of 14 rendered offers. All the differences reached the sampled encoders.

* On MJPG the later openings stayed at 4/14 with zero pairs. Every score matched. Mean held travel across all offers fell from 16.26 to 9.90 counts with learning. Measured jerk per speed rose from 560 to 577.
* On projected views both earned 39 openings and nine pairs. Across later offers one pair gained and one lost, net −1 excluding the most favorable room. The only run of four occurred with frozen memory in room 6, offer 2 (zero-based). Mean held travel fell from 14.46 to 8.46 counts and measured jerk per speed rose from 565 to 570. No evidence here of a scoring gain. [Follow-up results](followup.json)

## Reproduction

[Witness](../../scripts/continual/clear_release97.py) · [Panel](../../scripts/continual/clear_release97_panel.py) · [Score](../../scripts/continual/clear_release97_score.py) · [Follow-up](../../scripts/continual/clear_release97_follow.py) · [Reviewer](../../scripts/continual/clear_release97_review.py) · [Checksums](files.sha256)

Use table-tennis with the [CL2092 environment](../cl2092_ready_clock/README.md) and the pinned public source available locally via Git. Work began at `2d5c4800b5c0504a8acadf9f1849eabf3c693238` with CL2092 in the shared checkout. Its sources and results are pinned from `ab8b06fc0f6952a697e341c0ba3f2e6281c94f4e`. The simulation reads published timings via `git show`. No code from the physical branch is run. The reviewer itself needs only standard Python.

From the repository root these commands verify existing outputs. Append `--record` to the five modules to generate absent outputs in a separate copy retaining the protocol and follow-up plan. Preserve all CL2092 inputs.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 1 .venv/bin/python -m scripts.continual.clear_release97_panel proxy
taskset -c 1 .venv/bin/python -m scripts.continual.clear_release97_panel mjpg
taskset -c 1 .venv/bin/python -m scripts.continual.clear_release97_score
taskset -c 1 .venv/bin/python -m scripts.continual.clear_release97_follow
taskset -c 1 .venv/bin/python -m scripts.continual.clear_release97_build
taskset -c 1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_clear_release97.py
sha256sum --quiet -c artifacts/cl2097_clear_release/files.sha256
```

The 15,425 main and 3,369 additional numeric exchanges replayed. Integrating the same receipts reproduced the sampled encoders and full trajectory hashes through the held response. An initial follow-up validation stopped before saving any comparison due to Python tuples compared with JSON arrays. The corrected run validates the serialized representation. Production modules used 287.10 measured parent CPU seconds across the main runs, score, follow-up and final packaging. This excludes imports outside timed sections, compiler children, inspection, repeated checks, the failed precheck, tests and browser verification.

The demo re-renders the first ordinary MJPG record, checks all captured numeric marks and clocks and includes JPEGs within 310 ms of activation. All 17 tests passed. The example rendered in an offline Chromium page from the generated HTML content, with both cameras, keyboard controls and a narrow viewport checked. Direct local-file navigation was blocked by the test browser's policy. No Windows test, private recording, live camera, motor or physical trial.
