# CL836 · Five of 18 visually adjusted drops reached eight consecutive active hits

[Protocol](PROTOCOL.md) · [Extensions](../../scripts/continual/crossed_ends.py) · [Verification](../../scripts/continual/crossed_ends_score.py) · [Scores](results.json) · [Tests](../../tests/test_crossed_ends.py)

**All 13 open flights from [CL834](../cl834_crossed_desk/README.md) ended.** On the same 18 releases visual adjustment with pitch updates yielded 83 active hits. The update rule with zero adjustment yielded 57. With the same visual preparation and pitch updates disabled, the count was 40. Both differences remain positive after removing the most favorable release or the most favorable three-release group. The visually adjusted learner still had a median longest run of only 1.5. CL834's motion and early-response concerns stand.

## Whole flights

Every controller had two misses in its 18 releases. The first contact was passive. Active hits require upward paddle speed above 50 mm/s and rise of at least 45 mm. In-band hits require 140–180 mm of rise as well. A pair requires active second and third contacts. Through four also requires the fourth. Runs count consecutive active contacts anywhere in the flight.

| Controller | Active second | Pair | Through four | Active hits at 2 s → end | In band at 2 s → end | Runs ≥8 | Median / best run | Edge / settled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero adjustment, updating | 12 | 5 | 3 | 24 → 57 | 5 → 27 | 2 | 1 / 24 | 16 / 2 |
| Visual adjustment, updating | 11 | 9 | 7 | 38 → 83 | 12 → 46 | 5 | 1.5 / 24 | 12 / 6 |
| Visual adjustment, frozen | 12 | 7 | 5 | 33 → 40 | 4 → 8 | 1 | 1 / 8 | 10 / 8 |

The six waits per controller stayed at their prepared targets. No earlier active classification, pair or through-four count changed at either extension. Of the 13 extensions, 12 ended at the edge and the frozen flight on 83415 settled. Only two remained open at eight seconds. Both had their last contact at 9.115 s and ended by the 30 s check. No flight is censored.

**On 83415 both updating variants produced exactly the same 24 active hits, 23 in band.** The +0.035° visual estimate rounded to a zero command. Preparations, commands, detections and contacts were identical through termination. This also happened on 83402 and 83412. The shared maximum gives no evidence for a benefit from alignment. With pitch updates disabled, 83415 produced five active hits and none in band.

## Where the gains occurred

Each entry below gives active hits, in-band hits and number of releases reaching eight. For each metric separately, omit its largest favorable paired release or its largest favorable three-release group. The final column removes the shared longest release, 83415, from both sides.

| Visual updating minus comparator | All | Drop best release | Drop best group | Drop 83415 |
|---|---:|---:|---:|---:|
| Zero updating | +26 / +19 / +3 | +10 / +11 / +2 | +10 / +11 / +2 | +26 / +19 / +3 |
| Visual frozen | +43 / +38 / +4 | +24 / +15 / +3 | +25 / +16 / +2 | +24 / +15 / +3 |

Removing 83415 leaves 33 / 4 / 1 for zero updating, 59 / 23 / 4 for visual updating and 35 / 8 / 1 for visual frozen. Best remaining runs were 18, 17 and 8. Dropping each controller's own longest release instead removes 83414 for frozen, leaving 32 / 0 / 0 and a best of seven. That last comparison uses different releases across controllers.

| Controller | Rigid, 9 releases | Flexible, 9 releases | Rigid median run | Flexible median run |
|---|---:|---:|---:|---:|
| Zero updating | 29 / 4 / 1 | 28 / 23 / 1 | 1 | 1 |
| Visual updating | 49 / 16 / 3 | 34 / 30 / 2 | 4 | 0 |
| Visual frozen | 25 / 0 / 0 | 15 / 8 / 1 | 2 | 0 |

- **Visual adjustment** increased active counts on seven releases and decreased them on 83408, 83410 and 83413. It added runs reaching eight on 83403, 83407 and 83414 without displacing any. On level rigid release 83408 the −0.41° estimate led to +0.176° per pitch axis. The run shortened from 18 to eight even as in-band hits increased from four to seven.
- **Pitch updates** increased active counts on nine releases and decreased them on 83413. Runs reaching eight were gained on 83403, 83407, 83408 and 83415 with no losses. The entire flexible net gain of 19 active hits came from 83415. The remaining eight flexible releases netted zero.
- **Early tradeoffs** persist. Against zero updating, visual updating gained an active second on 83406 and lost it on 83410 and 83413. The missed release shifted from 83411 to 83410, with 83401 missed throughout. Against frozen, visual updating lost the active second on 83413. Pairs and through-four counts gained four each against zero updating and two each against frozen with no displacements. Both early gains against frozen were confined to the rigid tool.

Use [CL834's matched motion window](../cl834_crossed_desk/README.md) for movement comparisons. With visual adjustment the medians of jerk per speed and reversals per moving second rose 14.5% and 16.1% over zero updating, both beyond the 10% margin. The different extension lengths preclude direct comparisons of final pose or post-expiry travel. This is a completion of the same simulated panel under the nominal [fixed grip](../cl829_gripper_reference/README.md). It supplies no independent replication, active table transfer or hardware validation.

## Reproduction

From the repository root use the CL829 environment with Node, OpenCV 4.12, MuJoCo 3.17.0 and the pinned public [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) Git object. The first command below the exports recreates the 15 incremental archives with two workers. The score command alone uses the checked-in archives. Generation took 119.50 Python CPU seconds and verification 27.41, totaling 146.91 excluding Node and tests.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.continual.crossed_ends
python -m scripts.continual.crossed_ends_score
python -m pytest -q tests/test_crossed_ends.py tests/test_crossed_desk.py
```

Each stage starts at the original initialization and uses [fixed direction](../cl833_fixed_direction/README.md), all 30 preparation reads and the continuous mechanical and sensor history. Generation matches every prior trace and detection exactly, allowing only the last pending rise to increase. The scorer checks input hashes, reconstructs the calibration captures and replays the public controller, observed packets, simulated motion and contacts for all 54 offers and 18 waits. `groups` contains per-release data, `extensions` the cutoff checks and last contact times, and `effects` paired visual-updating differences against `learn` (zero updating) and `frozen` (visual frozen). The freeze disables only the within-drop pitch fit. `horizon` is the verification cutoff in seconds after release.
