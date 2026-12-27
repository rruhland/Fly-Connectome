# CL1719 · Early sideways velocity and the next rebound

**Keep the controller unchanged.** The early image displacement often gives a useful direction. It does not supply a reliable correction size. A conservative rule missed 13 of 19 opportunities at a 100 ms deadline and all 19 on conservative magnitude. These are reused development movies and a public read-only camera record. No controller intervention or hardware test.

[Protocol](PROTOCOL.md) · [Measurements](../../scripts/continual/departure_direction_read.py) · [Estimator](../../scripts/continual/departure_direction.py) · [Grading](../../scripts/continual/departure_direction_score.py) · [Data with input hashes](results.json.gz) · [Tests](../../tests/test_departure_direction.py)

## First flight versus second departure

Replay [CL1714](../cl1714_repeat_cause/README.md)'s changed-arm prior. Of 48 lively assignments, 44 had a first power, representing 12 source films. Suppressing true outgoing y once at physical contact two had gained a pair on 19 of those assignments from eight films. These hindsight groups serve for diagnosis only. Each column counts arms sharing images. Grade sign and speed against the **unmodified** departure at impact two. Count calls with 100 ms or more remaining. “Clear” means correct sign and speed magnitude at least radial excess divided by flight time, an optimistic fixed-crossing diagnostic. A speed estimate is not an achieved speed change.

| Input and rule | Timely / 44 | Correct | Error mm/s | Correct of 19 gains | Clear of 19 |
|---|---:|---:|---:|---:|---:|
| Fixed origin, two marks | 44 | 36 | 90 | 19 | 7 |
| Fixed origin, three marks | 40 | 34 | 88 | 19 | 8 |
| First unambiguous interval midpoint | 6 | 6 | 52 | 6 | 4 |
| Subtract height × tan(8°), two | 44 | 34 | 102 | 12 | 11 |
| Add height × tan(8°), two | 44 | 20 | 188 | 13 | 7 |
| Moving face, two | 44 | 44 | 87 | 19 | 9 |
| Face plus nominal encoder motion, two | 44 | 36 | 103 | 19 | 6 |

The original two marks, read times and first positions match CL1714. Erasing and reversing the slope increased mean absolute error to 166 and 250 mm/s. Median two-mark lead was 161 ms. Of 24 unambiguous intervals, median lead was 94 ms. The six timely intervals were entirely 169321 and 169322 in one camera group. Their matched raw error was 97 mm/s. None of the six nearest-to-zero bounds cleared the minimum. No sign or magnitude promotion gate passed. Shearing coordinates after detection holds visibility fixed and tests cross-axis mixing only. Encoder compensation uses a local tangent and 40 ms assumed image age.

The wider comparison reuses CL1652 carry, CL1668 flex, CL1693 erase (source above), CL1705 prior and CL1709 prior. These are 120 drops plus 20 holds in coupled simulation. There were 117 second contacts and 112 two-mark estimates on these. No hold issued. On the 96 timely calls, first departure sign agreed 89 times with 21 mm/s mean absolute error. The true direction changed across the next contact 16 times. Second sign agreed 75 times with 77 mm/s error. By source in the order above, agreement was 13/15, 18/22, 16/19, 12/21 and 16/19. Weak gave 29/39 and lively 46/57. Second contacts with over 50 mm/s speed and at least 45 mm rise gave 73/94, others 2/2, ignoring expiry for this split.

Moving face gave 82/96 correct with 68 mm/s error versus 72/96 and 84 with encoder compensation. The two shear directions gave 66/96 and 45/96. A third mark cut native coverage to 62 with 51 right. The interval rule gave 7/7 on time, with 43 other calls late. The moving reference might include helpful paddle motion, but this comparison cannot separate that from viewpoint or correlated errors.

## What removes coverage?

For each prefix, intersect possible sideways velocities and image shears consistent with one intercept. Bound each mark independently by 2 mm per axis and 3 ms on its clock. For either clock model the possible intercept intervals must overlap. Splitting by signs of speed and shear makes these linear inequalities. Clip a polygon per quadrant and take outer extrema across both clocks and scale multipliers. Require feasibility under both clocks. The interval describes constant-speed first flight under these assumptions. It has no coverage guarantee across a collision.

[Exploratory supplement](UNCERTAINTY.md) · [Calculation](../../scripts/continual/departure_direction_margin.py). At the two-mark read, with both clocks, timing and scale stress retained, 19 gain signs held with exact coordinates and known orientation, eight with 2 mm error alone, six with 8° shear alone and zero with both. At perfect localization the median shear tolerance was 6.54°. Even relaxing the sequential deadline to 67 ms gave 12 correct timely gain signs with zero conservative magnitudes clearing.

## Public Desk 65

Use [CL1685](../cl1685_desk_rise/README.md)'s first retained rise and [CL1470](../cl1470_desk_impulse/README.md)'s public optical and readings CSVs at commit `aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91`. All eight early slopes relative to the face point positive under either encoder sign and all assumed ages. Only 4 / 3 / 2 readings have 100 ms left before the second apparent image low at ages 10 / 40 / 70 ms. At 40 ms the three are 52–54. Of those, only 53 has two retained readable positions following the low. Their direction across all eight is positive six times, equal to always guessing positive. Switching to low-to-next displacement changes three signs (51, 53 and 57). There is no absolute center, world velocity, verified impact, calibrated age or evidence of a physical correction here.

Run from repository root with one numerical thread and access to the public commit. Default verification compares decompressed bytes, including repository-relative inputs. Use `--record` only for first creation in a clean copy. Four tests passed. Single-core CPU was 1.62 seconds to record, 1.76 to verify, 0.31 for the supplement and 0.83 for tests. Earlier debugging and pilot runs used about 8 more CPU seconds. No new rendering, parameter search or updates.

```sh
.venv/bin/python -m scripts.continual.departure_direction_score
.venv/bin/python -m scripts.continual.departure_direction_margin
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_departure_direction.py
```
