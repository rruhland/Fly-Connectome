# CL2098 · More practice games within the original launch limits

**Use the strict synthetic stream for the next development comparison.** The [native probe](summary.json) produced 120 playable first deliveries in 128 starts. Every start remained in the [service ledger](replacement.json), including one requiring two replacement feeds. The near arm received zero commands throughout. This checks launch quality and accounting only. No active player, competitive allocation, training, new qualification score or hardware activity.

### Why a separate source

[CL2077](../cl2077_rival_field/README.md) had 19 eligible historical launches inside the original box. After widening by 5% of each span at both ends, 23 of 24 enrolled starts were outside it. That sample describes the remaining measurements. Under the [synthetic law](../../scripts/continual/new_matches98.py), only 2,184 of 28,109 proposals inside the widened range were in the outer shell, or 7.8%. No inference about the original measurement population follows from that percentage. The former protocols and recordings remain untouched.

Draw correlated launch position, velocity and spin. Aim horizontally towards a random location on the far half, estimate vertical speed from travel distance, gravity, drag and approximate lift, then add vertical error. The independent pre-flight rule admits the first proposal strictly within all six original TT301 position and velocity bounds. Neither native flight nor a player, referee, reach certificate or outcome can affect this decision. The source uses published aggregate statistics and no recorded examples. Aims are uniform across x −.60 to .62 m and depth .36 to 1.35 m. Distribution shapes, errors and physical dependencies are modeling choices.

[Sample audit](sample.json) over 32,768 joint proposals. Speed and spin below are magnitudes at launch. Columns give the 10th, 50th and 90th percentiles.

| Population | N | Speed m/s | Spin rad/s |
|---|---:|---|---|
| Synthetic strict | 25,925 | 4.49 / 5.44 / 6.39 | 23.8 / 50.9 / 88.1 |
| Synthetic expanded | 28,109 | 4.51 / 5.46 / 6.46 | 23.8 / 50.9 / 88.0 |
| Synthetic shell only | 2,184 | 4.78 / 5.80 / 7.10 | 23.4 / 51.9 / 87.1 |
| [Published DeepMind aggregate](../tt25/recorded-secondary-reference.json) | 13,088 | 4.22 / 5.50 / 7.18 | 23.1 / 54.5 / 90.2 |

Strict median height, upward speed and lateral-axis spin were .429 m, 1.48 m/s and −38.1 rad/s against [.429, 1.44 and −38.7 on the rotated TT301 population](../tt301_rotated_releases/README.md). Original direction medians were .332, 2.01 and −22.9. These differ materially. The TT25 aggregate covers a different mix with a wider speed range. The strict synthetic stream underrepresents its fastest tail. The medians guided the model, so their proximity is a calibration check. The cited aggregates do not specify joint correlations or actual game frequencies. [Google DeepMind source](https://github.com/google-deepmind/competitive_robot_table_tennis/tree/54cf18e41a8f134d98ad38710001ed50aabb8ebc) under CC BY 4.0.

In the strict draws, x versus lateral velocity correlated −.458, height versus upward speed −.287, and forward versus upward speed −.397. Permuting velocity components separately preserved every scalar marginal and reduced those correlations to about zero. Projecting the straight horizontal path to y=.85 m put 2,710 shuffled shots beyond the table width against 41 joint draws. This illustrates dependence and makes no prediction about physical success. Neither projection enters enrollment.

### Native stationary practice

[Fixed protocol](PROTOCOL.md) · [Practice tapes](practice.json.gz) · [Results](summary.json). Native stand, stock geometry, TT2260 responsive partner, alternating compact and lateral opening exposure. Zero joint commands. No outcome-based exclusion. The intervals below are descriptive Wilson 95% intervals for availability over all first draws.

| Window | Legal outward | Playable | Availability interval | Bounce left / middle / right | Stationary contacts |
|---|---:|---:|---|---:|---:|
| Strict | 124/128 | 120/128 | 88.2–96.8% | 37 / 41 / 42 | 36 |
| Shell | 125/128 | 123/128 | 91.2–98.3% | 42 / 42 / 39 | 44 |

Middle is within 7.5 cm of center. Strict incoming bounces spanned −.193 to .238 m laterally and .513 to .754 m from the net at the 10th and 90th percentiles. Their median speed was 4.46 m/s, spin 39.7 rad/s and flight from far contact .469 s. Shell medians were 4.46, 45.3 and .456. The edge change in outgoing feeds did not translate into an equally large incoming speed difference. All 243 deliveries supplied a crossing at y=−1.10 m. Across the strict compact and lateral exposures, 61/64 and 59/64 deliveries were playable. The middle 80% crossing widths were .287 and .456 m. The fixed paddle touched 25/61 compact and 11/59 lateral balls. These exposure differences were observed on a stationary arm.

Every probe has a native score. Independent uncached replay checked the first eight points in each window. The opener does not report the later-shot selection index, so a zero recorded opening fallback count cannot establish absence of repairs. [Service check](CONTINUATION.md) applied the CL1970 game loop and both TT462 score paths to the entire stationary history. Fourteen additional services for 13 unavailable openings were independently replayed. All 256 ended at an arm fault and all had score zero. The original first-service rates above remain unchanged. With no scored arm ball the opponent rally reply rate is undefined.

[Supplemental request diagnostic](PRESSURE.md) · [Results](pressure.json). On the 128 strict cards and legs 1–24 with identical seeds, switching a hypothetical prior crossing from low, slow and left to high, fast and right changed 2,352 of 3,072 TT2260 requests, including 2,173 side changes. The requests covered 1,508 regular, 974 depth and 590 arc, with requested pace 2.35–4.77 m/s. These are request-function checks only. Measure realized changes, fallback, timing and reply fraction on active play.

### Future game integration

[Study adapter](../../scripts/continual/new_matches98_match.py) · [Score audit](../../scripts/continual/new_matches98_referee.py). A future offline CL can put the following in its own driver, set the new directory and fixed sample size in source, and document donors, thresholds and controls in its own protocol before running. Use a fresh CL number for each disjoint comparison. CL2098 is spent. The illustrated driver has not been run on a learner.

```python
import sys
from pathlib import Path
sys.setrecursionlimit(7800)
from scripts.continual import rally_continuation95 as donor
from scripts.continual.new_matches98_match import Study, write_once

root = Path("artifacts/clNNNN_new_question")  # replace NNNN in the new driver
study = Study(root, donor, 24, Path(__file__))
if __name__ == "__main__":
    if sys.argv[1:] == ["seal"]:
        study.seal()
    elif sys.argv[1:] == ["play"]:
        study.play()
    elif len(sys.argv) == 3 and sys.argv[1] == "verify" and sys.argv[2] in donor.ROLES:
        role = sys.argv[2]
        write_once(root/f"result-{role}.json", study.verify(role))
    else:
        raise ValueError("Expected seal, play, or verify ROLE")
```

Run each command separately in the environment below. First seal once, then play to completion, then verify each role. CL2095 supplies carry and frozen. The CL2077 module `rival_field77` also supplies reference. The donor loader retains its historical source checks and training fixture, while only fresh synthetic draws supply play. The adapter writes its own declaration before generating cards and locks the code, donor, protocol, role list, number, order, first fingerprints and replacement recipe. It redirects only the single-worker serve functions during the study, then restores them. Keep the same memory within each role across new services and starts, preserve failures and resume by verified public action reissue. Run the verification step in a clean process. It reissues the public commands, independently regenerates native events and overhead samples and checks the detailed clearance shadow at every physics substep. Review unsupported approaches, clearance, all per-start counts, actual opponent switches and fallbacks, paired gains and displaced wins with and without the largest gain, early and late changes and motion before any advancement. Pair the saved games through `rival_stride63_score.pair` for first divergences. The commissioning probes tested the stream adapter and score paths. The complete learner wrapper remains untested.

Study, window, start, service and purpose occupy separate fixed-width bits. All camera reset IDs, partner seeds, reply seeds and sampler seeds exceed the historical range. Capacity is 65,536 starts per CL and 65,536 services per start. Exhaustion is an error. Never substitute another start. Distinct starts with a common updating learner do not yield independent outcomes. Keep independent histories for replication. A larger future confirmation can increase the start count in a new sealed CL, with independently verified complete scores, the ≥30 median and ≤1 immediate failure requirement for a fresh panel of 24, a verified 100 and ≥99% legal opponent replies. Treat this as a new synthetic population. Neither a new key nor a seal is evidence of distributional novelty or cross-population performance.

The deterministic check covered 65,536 openings and 6,144 replacements, 71,680 distinct physical fingerprints and 286,720 distinct integer addresses. Every draw matched in reverse order. Mean 1.271 proposals per accepted strict shot. Retained CPU about 197.37 s including both supplemental checks, excluding tests and setup. The [tests](../../tests/test_new_matches98.py) include unavailable feeds, carried credit, timeout, changed draws, missing starts and unexpected restarts.

### Reproduce the practice checks

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate checkout with generated JSON outputs absent from this directory. Retain all three protocols. No study allocation is required.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 4 .venv/bin/python -m scripts.continual.new_matches98_score sample
taskset -c 4 .venv/bin/python -m scripts.continual.new_matches98_native
taskset -c 4 .venv/bin/python -m scripts.continual.new_matches98_score native
taskset -c 4 .venv/bin/python -m scripts.continual.new_matches98_pressure
taskset -c 4 .venv/bin/python -m scripts.continual.new_matches98_continue
taskset -c 4 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_new_matches98.py
```

[Checksums](files.sha256) · [Decision](decision.csv)
