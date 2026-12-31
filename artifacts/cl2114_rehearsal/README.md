# CL2114 · Rehearse the learned SO-101 bounce policy offline

[Download rehearsal.pyz](rehearsal.pyz) · [Demo numbers](demo.json) · [Three saved examples](review.json) · [Full check](summary.json)

One standard Python program reproduces **26,880 out of 26,880 joint decisions** from [CL2111](../cl2111_reversal/PROTOCOL.md), including all 3,115 face updates and 286 rebound updates. These are development simulations. The program has **no device, launcher, network or motor checkpoint interface**. In the included negative example, the ball reverses rapidly in closed fingers and still triggers at 300 ms. Neither this cue nor a button confirms release or a clear path. Keep this program separate from physical control.

## Try it in an empty folder

Download the one file and run these commands in its folder. Use Python 3.12 or 3.13. On macOS or Linux substitute `python3` for `py -3`. No additional packages, simulator, video files or equipment are needed.

```powershell
py -3 -I -S -B rehearsal.pyz demo
py -3 -I -S -B rehearsal.pyz demo --drop 2
```

The two examples use synthetic numeric marks from paired 640 × 480 MJPG cameras. Each starts with the acquired [CL2107 motor](../cl2107_rebound_practice/PROTOCOL.md) and empty local memory. Each includes eight attempts in order.

- **Acquired** follows the same learner that issued the simulated targets. On drop two, read 15, the learner proposes **−8, −8, −5** nominal counts for shoulder lift, elbow flex and wrist flex. Freezing both memories gives **−8, −5, −5**. The logged issue matches the learner. At the next sample those encoders changed by **−1, −10, −3**. Earlier targets can still be moving the arm.
- **Earlier** follows [CL2092](../cl2092_ready_clock/README.md) with public timing patterns and a different movement policy. This is a different release condition and arm simulation. Drop two has five changed issues before the new policy even proposes one. The two policies are 167 ms apart at activation. Attempts five and eight end with a timing interruption. Neither changes the memory carried to the next attempt.
- **Closed fingers** is an independent negative example. It ends at the first erroneous cue. There is no active receipt or new lesson. Across all 80 [held and free checks](../cl2111_reversal/HAND.md) the portable learner recovered every original cue. Five of eight fast supported reversals triggered in the higher simulation.

**Wait** counts reads before logged activation. **Proposed** counts enabled decisions including deliberate zero changes. **Later** measures the first enabled decision relative to recorded activation. **Overlap** requires a valid logged active reading and receipt. **Mismatch** compares nominal changes across all five joints on those reads. **Changed** compares against both memories frozen on the same observations and actual receipts. **Face** and **Curve** count committed updates so far. A rejected lesson leaves both counts unchanged.

The detailed display shows pitch changes relative to each read's actual incoming reference. A count is 1/4096 of a turn. **Next q** uses the next measured encoder sample, including terminal feedback when present. **Ack** measures time from sampling until receipt. **Gap** subtracts logged exchange duration from 50 ms. Only the earlier example has reconstructed Ready exchange timing. In Acquired the CL2111 simulator uses a fixed 7.602 ms receipt delay and supplies no pre-sample cost, so its 42.398 ms remainder is bookkeeping. Neither measures the time needed to execute this software on a device.

## Review existing numeric copies privately

If you already have an activated non-demo desk PAN Ready v3 record, put a **copy** in the same private folder. Use plain local filenames in time order, with the same held reference, installation and host clock. No recording is needed to try the program. The three [public synthetic example files](../cl1952_field_receipts/example/) can also be used to reproduce [review.json](review.json).

```powershell
py -3 -I -S -B rehearsal.pyz review 001.json 002.json 003.json
py -3 -I -S -B rehearsal.pyz review 001.json 002.json 003.json --drop 2
py -3 -I -S -B rehearsal.pyz review 001.json 002.json 003.json --json
```

The program prints only after reviewing the full input. It makes no files. Keep output private. The JSON includes relative timing, each proposed five-axis change for all controls, actual rounded issue, subsequent measured change and before/after adaptation statistics. Pan and roll are zero in this learned proposal. Actual logged movements on those axes remain visible. The gripper has no proposal. Re-run with preceding files in the same order to reconstruct memory. Start a new history after a setup change. The program cannot infer a grip or mounting change from a matching target.

The [pinned recorder](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/practice.py#L124-L161) saves registered side detections and the already paired wrist marks, together with numeric command exchanges. Keep the waiting prefix. The [strict reader](../../scripts/continual/field_receipts.py) expects desk1, pause2 and react1, with actual sampling and processing clocks. It validates issued targets against requests, plus terminal feedback, continuity and receipt times. The program rejects links, malformed data, mixed recording types and overlapping local attempts. It neither re-pairs marks nor rotates the wrist again. Saved initial memory, optical vertical point, later grades, scene identity and the recorded activation flag stay outside the actor. Interrupted or ineligible attempts cannot update subsequent history. Validated idle gaps are allowed only while still waiting on an unchanged target.

This is a replay of the recorded path. **A proposed movement is never substituted for an actual receipt.** The initial prediction after a different logged action already depends on that earlier policy. The shadow can rehearse learning from those measurements. It cannot say where the ball or arm would have gone, score a counterfactual bounce, count all missed offers from activated files, or verify readiness for a physical drop.

## What the chronological check found

The [portable learner](../../scripts/continual/rehearsal114.py) uses the original reversal detector with the accepted side stamp. It applies the learned rate law, bounded on the actual reference, and adjusts the nine face-response coefficients from earlier measured tool motion and acknowledged changes. After an admitted optical turn, it updates the apparent rebound and arm timing statistics. The first hypothesis on every offer comes from earlier evidence only. The [builder](../../scripts/continual/rehearsal114_build.py) takes the readout coefficients from the pinned CL2085 package and CL2107 acquired fit. The [scorer](../../scripts/continual/rehearsal114_score.py) imports the resulting package and checks every chronological decision. The scalar port uses explicit ordered sums and a four-column pivoted solve with fused differences to reproduce native floating-point updates.

For CL2111, 160 updating, 160 fully frozen and 128 with only the face correction frozen give 448 trajectories of 60 reads each. Reconstructed numeric exchanges use observed starting positions and the actual sequence of issued targets. A fixed registration, synthetic timestamps for otherwise missing supervisor stages and unchanged gripper complete the example format. In the full check the target remains held after optical expiry. The operator demo stops at the terminal reading. **All flags for engagement and expiry, trigger vectors, proposed radians, optical evidence, per-axis response estimates, face prediction errors, and saved learning state matched exactly** on these histories. The check starts every eight offers from empty local memory. It never restores from reference state to correct a discrepancy.

For each updating path below, every enabled proposal agreed with the logged issue. The four change columns count reads differing from that policy on the same inputs. Reset restarts both memories each offer but still learns within the attempt. The same historical releases recur across models. No new performance or generalization test was run.

| CL2111 observations | Enabled / offers | Both frozen | Reset | Face frozen | Curve frozen | Measured movement after retained target |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary projected | 1,492 / 64 | 873 | 854 | 367 | 826 | 90/130 |
| Higher projected | 1,571 / 64 | 1,010 | 1,001 | 277 | 977 | 66/95 |
| Higher rendered | 968 / 32 | 622 | 616 | 166 | 611 | 57/84 |

On rendered observations freezing both memories changed commands on three of the four first offers. Reset differed on none of those four and on all 28 later offers. A changed decision is evidence of adaptation, without proving benefit. Held references can coincide with changing encoders. There is no new evidence here of smoothness or of blade settling after a stop.

### Timing on the earlier policy

Using CL2092's simulated Ready sessions with reactive waiting and public status schedules, **all 74 activated offers already had a changed target** before the reversal cue. The median lag was 166.64 ms on each camera panel. There were 373 changed issues before these proposals. The smallest remaining interval after a completed active receipt was 27.367 ms under the 50 ms recorded exchange rule. This excludes failed cycles and is unrelated to the time available to reach the next contact.

| Earlier Ready stream | Recorded activations | Proposed | Overlap | Different from logged | Interruptions | Committed curves |
|---|---:|---:|---:|---:|---:|---:|
| Projected, 64 offers | 59 | 1,351 | 1,226 | 717 | 16 | 43 |
| Rendered, 16 offers | 15 | 322 | 302 | 163 | 4 | 11 |

Six inactive recordings account for 145 proposed reads with no active overlap. These yielded no lessons. In a separate fixed-cadence comparison, 64 flagged missed idle reads preserved all later memory states, proposal counts and counts of differences from each control. None of these tests addresses whether an earlier or later action would help a real drop.

## Reproduce and verify

[Plan](PROTOCOL.md) · [Decision](decision.csv) · [Tests](../../tests/test_rehearsal114.py) · [Checksums](files.sha256)

From the table-tennis checkout use the project environment for verification. The standalone program above uses only Python. To rebuild absent generated files in a separate copy, append `--record` to both module commands. Existing evidence is checked byte for byte.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -c 2 .venv/bin/python -m scripts.continual.rehearsal114_build
taskset -c 2 .venv/bin/python -m scripts.continual.rehearsal114_score
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rehearsal114.py
sha256sum --quiet -c artifacts/cl2114_rehearsal/files.sha256
```

The first production build including isolated children and score consumed 29.96 CPU seconds, excluding imports outside the timed sections, exploratory checks, tests and repeat verification. Sixteen tests passed. Isolated Linux CPython 3.12 and 3.13 produced the same demo summary. No Windows, hardware, launcher, settings, private recordings, fresh training or protected tests.
