# CL2134 · Which camera readings arrived in time?

[Download the offline reviewer](ready-optics.pyz) · [Example timeline](demo-images.json) · [Timing checks](numeric.json) · [Missing data](gaps.json) · [Plan](PROTOCOL.md)

The [CL2111](../cl2111_reversal/README.md) and [CL2130](../cl2130_power_practice/README.md) reversal can be recovered from complete, stamped numeric marks. A saved clip can sometimes support a second look at the fingers. **Neither result proves release, contact or clearance.** The numeric check triggered while fingers were still holding the ball in 5 of 16 fast simulated descents. The image checks also miss visible supports. An independent supervisor remains essential. There is no motion, camera, network, training, device or checkpoint interface.

## Try the self-contained example

Use the single file [ready-optics.pyz](ready-optics.pyz) with Python 3.10 or later. The default timing check needs only the standard library. From its directory on Windows run

```powershell
py -3 -I -S -B ready-optics.pyz demo
```

On Linux or macOS replace `py -3` with `python3`. The example is a synthetic [CL2129](../cl2129_field_proof/README.md) patterned scene. The earlier paired cue missed the fourth offer. The first rapid reversal appears on **read 20**, at the logged activation. These offsets use host milliseconds relative to that read. Negative values arrived earlier.

| Event | ms |
|---|---:|
| Wrist mark corroborating prior descent | −58.32 |
| Processing complete for that wrist mark | −57.32 |
| Later side mark completing the rising pair | −10.26 |
| Side processing complete | −5.45 |
| Read consuming the rising side mark | 0.00 |
| Before the first changed target write | +14.55 |
| Acknowledgment | +21.04 |
| First later sampled encoder difference | +100.35 |

The wrist mark shown on the reversal line is the one that corroborated descent. The latest wrist mark paired to the side frame on read 20 was newer, at −24.88 ms. The full [numeric timeline](demo-marks.json) preserves both the simultaneous pair and the earlier evidence. An encoder difference merely records a change from the write read. It cannot establish when the blade began moving or why.

## Review an existing local copy

Use only trusted local copies, in a folder separate from the active system. The [v3 reader](../cl1952_field_receipts/README.md) expects a complete, non-demo desk PAN file with desk1, pause2 and react1. A numeric copy alone suffices for timing. To also match saved [DropClips](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/drop_clips.py), use an activated recording and a ZIP copy with the same stem. Use plain filenames in the current directory. Keep all copies and outputs private. The commands below are separate alternatives.

```powershell
py -3 -I -S -B ready-optics.pyz review 001.json
py -3 -I -S -B ready-optics.pyz review 001.json --clip 001.zip
py -3 -I -S -B ready-optics.pyz review 001.json --clip 001.zip --json
```

The second form links archive entries by exact stamp. The third adds read-by-read information, including when both marks finished processing, missing ball and face detections, repeated wrist observations, clip availability and omitted terminal feedback. Output contains no pixels, raw joint values or absolute host clock. If a cue appears **after a changed write**, it may depend on that action. It cannot establish what a different learner would have observed while stationary. In [three earlier public examples](gaps.json), the reversals arrived 158.67, 158.67 and 125.33 ms after that acknowledgment. No optical replay continues through invalid feedback, a relay hold or an unconfirmed receipt. The reader checks malformed timestamps and envelopes before producing a result.

To inspect selected saved images, use a Python environment that already has NumPy and OpenCV. Omit `-S` so the installed packages can load. There is no download or installation step in the app.

```powershell
py -3 -I -B ready-optics.pyz demo --images
py -3 -I -B ready-optics.pyz review 001.json --clip 001.zip --images --json
```

| Image result | Interpretation |
|---|---|
| seen | The CL2129 visual comparison passed on these copies. A held ball can produce this outcome. |
| withheld | The selected copied views failed the appearance comparison. A free ball can produce this outcome. |
| unavailable | A required mark, reference, registration, image or crop was unavailable. Neighboring images do not fill gaps. |

## What is recoverable

[Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) gives public activation and receipt timings. The extracts omit key waiting reads, wrist marks and original images. A replay of those physical detections remains unavailable. The Desk 58 spectator movie is simulated. No private log, clip or hardware was used here.

* The [optical calculation](../../scripts/continual/ready_optics134.py) consumes time, registered blade and completed observations, one observed batch at a time. It uses the existing [observer](../../scripts/continual/field_vision.py), [height screen](../../scripts/continual/field_session.py) and [reversal detector](../../scripts/continual/reversal111.py). It also reports all paired descent candidates. It never consumes recorded activation, target changes or a simulator contact to find the turn. Comparisons to the recorded action are added afterward. An inactive record uses first read as time zero. The first reversal and candidate descents are optical diagnostics, and do not select movements.
* The [archive reader](../../scripts/continual/ready_optics134_clip.py) reuses the [CL2097](../cl2097_clear_release/README.md) archive checks. Stamps must agree exactly. Native [Ready](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready_views.py) stores raw 640 × 480 table pixels and already rotated 480 × 640 wrist pixels. Table centers in the log are already registered. The new check applies the saved [raw-to-reference transform](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_scene.py) to table pixels once. It leaves wrist pixels untouched. It supports the ordinary baseline JPEG output of DropClips and 2 × 3 affine or 3 × 3 projective registration. A missing transform cannot be assumed to be identity.
* Registration quality and a shared physical reference cannot be inferred from timestamps. Warping may interpolate or pad pixels. Marks were computed on the original view and are left unchanged. Pixel comparisons on the copies can differ from the originals. Only the frames chosen by the existing history are decoded. A file linked by timestamp alone is no guarantee of good imagery. A mismatched activation time or malformed archive is rejected.
* Native DropClips begin no earlier than 600 ms before activation, with at most 220 frames per view. Some consumed exposures may have no image in that interval, and some clip images were never consumed. A recording ending without activation would generally have no DropClips archive. Frame ordinals, file times, late images and movement after stopping cannot substitute for earlier reads. Host timestamps cannot recover the shutter midpoint or physical time of release.

## Checks against public evidence

The [numeric audit](../../scripts/continual/ready_optics134_audit.py) required exact equality of the first reversal's full ten values, including its incoming candidate, timing, velocity and margin, or equal absence. It used the carried histories. These are reused simulated presentations with common starts. They are useful for verification and do not estimate success on a new desk.

| Saved histories | First turns | Matches, including absence | Turns without wrist |
|---|---:|---:|---:|
| CL2111, ordinary / raised / rendered | 63 / 64 / 32 | 160 of 160 | 0 |
| CL2130, ordinary / raised / rendered | 63 / 64 / 32 | 160 of 160 | 0 |
| CL2132, ordinary / raised / paced / delayed v3 | 64 / 64 / 64 / 64 | 256 of 256 | 0 |

In the separate CL2111 hands comparison, all 16 simulated free drops and five fast supported motions produced a reversal. None of 16 still, 16 copied descents or 16 slower dips did. Holding the ball during a sufficiently fast turn can fool the detector. This also limits what a future recording can establish.

The [pixel audit](../../scripts/continual/ready_optics134_pixels.py) regenerated all four CL2129 carried histories through the actual recorded reads, with issued motion and matched camera marks. The synthetic images are already in the common reference. Explicit identity transforms record this fact. All 42 original checks through activation or timeout reproduced exactly in raw pixels. Two offers had no activation. Among the 36 eligible comparisons in the other 30 offers, JPEG quality 95 changed 30 measurement vectors but none of the verdicts. The same 26 early and four later starts remained. This is development agreement on these scenes alone. The [example archive](demo.zip) contains the simulated camera buffers through the end of the exchanges and terminal read. It omits the extra post-hold tail. The [measurements](images.json) are paired by consuming read.

In the [missing-data checks](gaps.json), deleting the selected earlier wrist frame, shifting its stamp by a microsecond or removing all wrist copies leaves the numeric reversal on read 20 but prevents a pixel comparison. Dropping the numeric wrist marks removes the reversal even with the full clip. The older CL2097 synthetic pair supports timing but has no table registration metadata. In that case the image check abstains. No other pair is silently substituted.

## Verify or rebuild in the project

Use the same simulated environment and pinned public Git object as [CL2129](../cl2129_field_proof/README.md). These commands verify the existing results from the project root. The isolated timing app itself only needs Python.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c artifacts/cl2134_ready_optics/*.sha256
sha256sum --quiet -c artifacts/cl2129_field_proof/{files,inputs}.sha256
taskset -c 0 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_ready_optics134.py
taskset -c 0 .venv/bin/python -m scripts.continual.ready_optics134_audit
taskset -c 0 .venv/bin/python -m scripts.continual.ready_optics134_pixels
taskset -c 0 .venv/bin/python -m scripts.continual.ready_optics134_build
taskset -c 0 .venv/bin/python -m scripts.continual.ready_optics134_gaps
```

For a fresh build, use a separate checkout with this study's generated JSON, ZIP, PYZ and generated checksum lists absent. Retain PROTOCOL.md and plan.sha256. Run the four modules in the displayed order with `--record`. Each verifies existing files and writes only absent outputs. The [builder](../../scripts/continual/ready_optics134_build.py) includes the selected observer and validation routines, the synthetic pair and a member manifest. It checks the installed example, public copies and archive under isolated Python in a fresh directory and verifies that all files remain unchanged. The [tests](../../tests/test_ready_optics134.py) also cover malformed timing, orientation, registration, missing frames, stopping at interrupted feedback and rejection of ambiguous input paths. Production took 113.47 CPU seconds for the four recorded modules, excluding setup, pilot and tests.
