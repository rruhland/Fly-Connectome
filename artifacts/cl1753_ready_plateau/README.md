# CL1753 · What a saved Ready drop can show about blade motion

**[Download the offline reader](ready-plateau.zip)** · [Quick start](START.md) ·
[Reader](../../scripts/continual/ready_plateau.py) · [Plan](PROTOCOL.md) ·
[Timing follow-up](AGE.md) · [Evaluation](../../scripts/continual/ready_plateau_score.py) ·
[Results](results.json.gz) · [Tests](../../tests/test_ready_plateau.py)

A saved v3 attempt can show the blade moving **during a pause inside that
attempt**. The file ends before the separate return to Ready. It cannot
establish what happened after the final physical stop. Use a fixed table
camera. The reader only measures relative movement in the image.

Unzip the kit and run `python3 -I -B ready_plateau.py simulated.json`.
The simulated example, 173701, has nine equal readings over 267 ms.
Five eligible table-camera sightings cover 128 ms and show approximate
heights of 0, −1.59, −2.96, −3.19 and −2.57 mm relative to the first.
The 3.19 mm range falls to 1.61 mm removing the most influential sighting.
Allowing one encoder count admits an earlier part of the movement, increasing
the visible range to 8.98 mm. Readings on this simulated example cannot
establish the cause of physical vibration.

## Which part of the movement is available?

At the pinned public commit, [Ready](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready.py#L332-L348)
requests a hold before saving and executes its return in a separate session.
[Exchanges](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/sandbox_stream.py#L113-L119)
read positions before the next write. An optional
[terminal reading](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/practice.py#L147-L161)
can close the previous interval. The
[table centers](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/desk.py#L170-L217)
already use camera registration where available. Applied twice, the same
correction could create apparent motion. The reader displays the maximum
change in the saved map at the survey center as a separate diagnostic.

After activation and a measured response following a target change, check
all five joint values under the same target. Exclude substituted samples,
late exchanges, interrupted timing and broken reference continuity. The
longest continuous image span with at least two centers wins, regardless of
amplitude. Readings need to match within 1e−8 rad for numerical roundoff.
The wider comparison allows a total range of one count per joint across
the interval. A change can still occur between readings.

**Public hardware coverage is sparse.** Applying only timing, the three
rounded pitch columns and face presence to [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65),
only attempt 52 of 51–58 supplied a candidate with the main timing allowance.
51 and 53 had equal-pitch spans of 100 and 133 ms but insufficient matched
images. Relaxing to 60 ms admitted 53 as well. Those public extracts omit
pan, roll and fixed-frame centers. No physical displacement or real accuracy
follows. The reader has only been exercised on simulated and constructed
observations.

## Comparison on issued movements

Use the original and combined players on the 48 [CL1741](../cl1741_timing_margin/README.md)
offers. Across 96 attempts, four without activation stay in the denominator.
Convert available table centers, camera stamps, read times, issued references and
five rounded joint positions to a numeric v3 subset. Stop at simulated
expiry. No extra camera images or extended holds enter the reader. The
[CL1746](../cl1746_between_reads/README.md) reconstruction supplies the blade
height for grading only. Average 21 samples across each simulated exposure
then compare the range on exactly those sightings. `Outside` counts cases
with some part of an exposure outside the matching encoder interval.

| Joint range | Assumed image age | Cases | Outside | Median absolute error mm | Maximum error mm |
|---|---|---:|---:|---:|---:|
| Equal | 0–100 ms | 18 | 0 | .109 | .494 |
| One count | 0–100 ms | 27 | 0 | .161 | .560 |
| Equal | 0–60 ms | 23 | 8 | .113 | .528 |
| One count | 0–60 ms | 33 | 13 | .199 | 1.210 |
| Equal | Fixed 40 ms | 29 | 26 | .122 | .723 |

After seeing the 60 ms timing failures we widened the assumed age range
to 100 ms and retained the shorter comparisons. Actual device exposure
age remains unknown. The new main comparison retained four original and
six combined cases on the earlier roster, four each on the new roster.
Median visible range was 5.10 mm. Fifteen of 18 had enough marks to
measure an excursion beyond both endpoints. Replacing actual exposure
times with stamp minus 40 ms for grading raised median absolute error
to .235 mm with two cases above 1 mm.

## Noise and camera movement

With 200 independent uniform ±.5 px perturbations per constructed scenario
and one mm per pixel, a fixed center gave median apparent range .69 mm.
A 4 mm reversal gave 4.17 mm. Uncorrected camera drift of 2 px with a fixed
blade gave 2.01 mm. Perfect registration restored .68 mm and the map itself
shifted 2 px. Omitting alternate centers broke all spans. A residual camera
movement with the same shape as the example reproduces the whole reversal
even with an unchanged saved mapping. Neither a large reading nor an absence
of visible motion identifies the underlying mechanical response.

## Reproduction

From the repository root with the [CL1725 environment](../cl1725_preparation_effect/README.md)
and public Git object present, check the retained kit and reports with

```sh
sha256sum -c artifacts/cl1753_ready_plateau/files.sha256
.venv/bin/python -m scripts.continual.ready_plateau_score --verify
.venv/bin/python -m pytest -q tests/test_ready_plateau.py
```

For regeneration run the scoring command without `--verify` in a separate
copy with the ZIP and results absent. It checks the isolated command-line
reader, example outputs, malformed-file handling and unchanged file bytes.
Scoring used 2.77 CPU seconds on the retained run and 2.97 and 2.99 seconds
on earlier passes. The saved CPU field varies between runs.
