# CL010 · Coordinated commands moved contact inward but missed the faster shots

[Protocol](PROTOCOL.md) · [Results and file hashes](results.json) · [Reproduction code](../../scripts/continual/coordinated.py) · [Tests](../../tests/test_coordinated.py)

**Stop this local inverse and the nearest-shot transfer rule.** The 12 coordinated commands together rescued four later failures under both height shifts. Shuffling their joint assignments rescued three. The minimum was five and an advantage of at least two. Transferring a single previously successful correction using the early camera observation displaced one win and gained none.

These are teacher experiments on historical rapid replies. [CL007](../cl007_early_recovery/README.md) had already established the original results and tested single-joint commands. Replaying all 61 original shots and 1,830 individual probes reproduced the award, approach and departure. We used the [TT2160](../tt2160_deep_contact/README.md) pre-step recorder. A forward face hit requires the ball center to project within 76 mm of center on the forward side at first contact. Of the 14 original wins on the later panels, 12 hit the face and two hit the rim. Of 22 losses, seven hit the face, seven hit the rim and eight missed.

## What the teacher could change

For each individual shot the teacher measured how isolated joint movements changed the contact, then combined them to aim closer to center, increase drive, or both. This uses simulator measurements from repeated visits to the **same shot**. The table counts different original losses with at least one winning option at nominal height and both ±1 mm perturbations. The selected correction must stay identical across heights.

| Candidate set | TT2260 development | TT2280 | TT2290 | Later combined | New vs CL007 |
|---|---:|---:|---:|---:|---:|
| Coordinated | 0 | 2 | 2 | 4 | 2 |
| Shuffled | 1 | 2 | 1 | 3 | 1 |

Centering alone covered all four coordinated saves. All four had a nominal face hit. The drive objective alone covered one and combining both covered three. Among the 97 later centering attempts with contact before and after editing, median distance to center fell 11.2 mm. The corresponding shuffled median rose 2.4 mm across 92 retained contacts. These counts include multiple attempts per shot and exclude newly made and lost contacts. Mean realized command change after clipping was 1.342 vs 1.324 in Euclidean norm. Each shuffle used a random joint permutation seeded with 1014 plus zero-based case index, including identity permutations at indices 10 and 39.

## What transferred

| Rule | Nominal legal / 36 | Gained / displaced | Also passed both shifts / 36 | Gained / displaced under shifts |
|---|---:|---:|---:|---:|
| Recorded | 14 | — | 10 | — |
| Development-selected half-strength centering with test-shot teacher | 16 | 3 / 1 | 13 | 4 / 1 |
| Nearest earlier camera track without test-shot practice | 13 | 0 / 1 | 10 | 0 / 0 |

The teacher reused the **objective** and recomputed the movement at each test arrival. The camera rule reused the earlier **movement**. Of 25 development examples only four contributed nonzero corrections, all from previously legal shots. Six of 36 later tapes changed. This offers no evidence of learning to recover a fault. The original recorded action stream was held fixed outside the edits, so these results do not measure closed-loop play.

## Exploratory speed split

After inspecting the outcomes we split the later records at 4 m/s of incoming longitudinal speed from the public camera at commitment. Among 17 faster shots the original won four. The coordinated teacher rescued **zero of 13** losses even at nominal height. Half-strength centering reduced wins from four to three. Among 19 slower shots the original won ten and half-strength centering won 13 without displacing a win. Incoming height, available time, motor program and body state vary with speed. Do not infer a causal threshold or deploy a speed rule from this comparison.

The earlier [TT2310–2315](../tt2310_rapid_practice/README.md) whole-stroke practice suggests testing how often an ordinary experience can teach the arm which larger movement to use on a different arrival. Keep the faster group visible. Use the recorded decisions first to separate limited movement coverage from poor use of feedback.

## Reproduce

The report runs from checked-in records without a native setup. The capture section is optional. Four cores need to be available for the parallel stages.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.coordinated report
.venv/bin/python -m pytest -q tests/test_coordinated.py
```

```sh
.venv/bin/python -m scripts.continual.coordinated baseline
for phase in probes coordinated; do
  for core in 0 1 2 3; do
    .venv/bin/python -m scripts.continual.coordinated "$phase" "$core" &
  done
  wait
done
.venv/bin/python -m scripts.continual.coordinated nearest 0
.venv/bin/python -m scripts.continual.coordinated report
```
