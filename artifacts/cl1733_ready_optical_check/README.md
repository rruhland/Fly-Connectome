# CL1733 · Recover optical measurements from ordinary Ready records

**Existing Ready v3 drop files can support an offline check without another recording.** The complete numeric logger preserves separate table-camera centers. It can also save the blade outline. The reduced public Desk 65 CSV cannot supply either. The local script reports visible sideways drift, apparent gravity and one projected component of the resting paddle angle where supported. It issues no movement or adjustment.

[Download the offline kit](ready-optical-check.zip) · [Quick start](START.md) · [Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/ready_optical_check.py) · [Checks and packaging](../../scripts/continual/ready_optical_check_score.py) · [Results and hashes](results.json.gz) · [Tests](../../tests/test_ready_optical_check.py)

After unzipping, use Python 3.10 or newer. The example should give −86.35 mm/s, 0.68° and −0.68°. Substitute the path to a saved drop or drops folder for the example. No third-party packages, camera connection, video, private calibration, network or Git checkout needed.

```sh
python3 -I -B ready_optical_check.py example.json
python3 -I -B ready_optical_check.py "/path/to/runs/ready/drops"
```

## What the logger preserves

Read-only audit at [real-bouncing snapshot aa3cc1bef6b0](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91). Ready [saves activated drops after requesting hold](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready.py#L335-L351) in the selected root's drops folder. Each measurement enters [the attempt](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/attempt.py#L331-L373) before the numeric [record is assembled](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/practice.py#L124-L161).

| Field | What the reader can use |
|---|---|
| version, summary.demo, active | Require v3, non-demo and recorded activation. Activation is a reference time, never a contact label. |
| samples[].stamp, sampled | Frame clock and consuming feedback time. Require increasing stamps and nondecreasing reads. Check optional table processing times. |
| marks[] | Face center, table ball center and radius, wrist ball center and radius. Each can be missing. The reconstructed sample point alone loses lateral motion. |
| survey.blade | Resting face center and major radius, used to check stationary sightings. |
| onset.wrist | Wrist stamp and processing time, needed here to reproduce acquisition of the held scale for the drift estimate. |
| table_outlines | Optional frame stamp and 2×2 squared-axis matrix. Needed for blade angle. |

[DeskFrames.take](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/desk.py#L173-L227) uses the same coordinates for the side-view ball, blade and shape. [Registration](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_scene.py#L17-L38) may already have transformed all three to a common image. Do not reapply table_transforms. The [roll field](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/desk.py#L17-L47) derives from a joint pose search. It is not the table image correction. With the latest-wrist path enabled, [practice.save](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/practice.py#L234-L249) saves outlines only when available. Other profiles and older records may omit them. Earlier [plumb audit](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/plumb_audit.py#L14-L33) and [chord analysis](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_chord.py#L74-L116) also inspect the saved shapes.

## Three independent outputs

Use the interval from 900 ms before activation to 850 ms after. Look for five consecutive stable held marks before activation with the blade near the resting survey and a ball high above the blade. Never subtract a moving center from an airborne ball. Respect missing frames and acquisition timing. Evaluate one record at a time. An unknown grip or camera change between files prevents a reliable common reference.

1. For [CL1726](../cl1726_adaptive_level/README.md) drift, require timed wrist support at acquisition. Take the widest nearly equal-height chord on the first visible rising and falling arc, at least 96 ms long. Estimate horizontal displacement divided by time with a nominal 20 mm per held radius.
2. For [CL1724](../cl1724_resting_pitch/README.md) gravity, remove a constant and a time trend in each supported descent or rebound and pool the horizontal and vertical curvatures. Test each single-mark removal at fixed segmentation. A change above one degree or loss of support produces a note. This sensitivity cannot detect common bias.
3. For apparent blade tilt, require at least three usable major-axis angles within a two-degree span in the five stationary marks. Subtract the gravity estimate from their median. A shared rotation cancels in this difference. The result has no assumed mapping to joint directions.

Malformed or inactive files are skipped. Missing support suppresses affected readings. The report contains no input paths, absolute timestamps, joint references or tracker coordinates. It cannot establish true mount angle, a calibration relative to a previous wrist baseline, physical contact, launch spin, safe movement or an improved controller. No private records were read. Accuracy and support on physical recordings remain unknown.

## Numerical checks

Convert only the relevant measurements of all three actors from CL1726. These 72 simulated drops share 24 launch identities. A conversion uses one stationary measured ellipse rotated into the same coordinates and repeated during the held interval. Its purpose is to test the arithmetic and file format. It does not test successive noisy outline detections. Compare against the original observation stream and the pinned gravity function. All 12 holds were rejected as inactive.

| Measurement | Matching support | Largest absolute numerical discrepancy |
|---|---:|---:|
| First arc drift | 72/72 | < 10⁻⁸ mm/s |
| Image gravity | 72/72 | < 10⁻⁸° |
| Blade minus gravity under repeated-outline control | 72/72 | < 10⁻⁸° |
| Blade angle with outlines removed | 0/72 available | All suppressed |

The descent supported 68 and the rebound 72 curvature fits. The median largest one-mark shift was .111°, maximum .364°. Two older [CL1300](../cl1300_ready_feedback/README.md) numeric examples retained drift and gravity but lacked blade angle. [CL1729](../cl1729_gravity_precision/README.md) explains why the public reduced CSV must remain outside this comparison.

[Common rotation stress](ROTATION.md). Rotating all table measurements −10° or +10° without changing visibility left 67/72 and 65/72 reports supported. Among shared reports, the largest blade-minus-gravity discrepancies were .0014° and .2565°. Drift never changed sign. Maximum drift changes were 3.63 and 12.01 mm/s. This is a coordinate change only.

[Missing-frame check](CADENCE.md) · [Calculation](../../scripts/continual/ready_optical_cadence.py) · [Data](cadence.json). Retaining two of three marks in each of two phases on 24 prior movies left 19 and 20 usable drift measurements, 16 and 15 usable gravity estimates, and one changed tilt sign. Retaining every other mark left 12 drift measurements and **zero** gravity estimates. Activation and motion stayed fixed. This diagnostic must tolerate incomplete results on slow or irregular recordings.

## Verify

From the repository root with the public Git object, archived studies and one numerical thread, run the commands below. For initial creation in an empty output copy retaining the Markdown protocols and START.md, append `--record` to each of the three score commands. The downloaded reader needs none of those parent records to run.

```sh
.venv/bin/python -m scripts.continual.ready_optical_check_score
.venv/bin/python -m scripts.continual.ready_optical_check_score --bundle
.venv/bin/python -m scripts.continual.ready_optical_cadence
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_ready_optical_check.py
```

Single-thread CPU was 1.09 s to record, .42 s to package and check the isolated example, .47 s for the missing-frame supplement, 2.24 s to verify all three, and 1.04 s for seven passing tests. Earlier checks and debugging used about 5 more CPU seconds plus source inspection.
