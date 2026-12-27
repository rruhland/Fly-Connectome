# CL1938 · Remembering the first rebound helped more than updating on every drop

The stronger opening helped the soft ball, while the earlier motor sustained more ordinary rebounds. Across 48 new simulated offers one optical measurement per six-drop stream gave **37 powered lifts vs 34 with the best fixed movement**. Updating from every measurement earned 36. The additional evidence did not improve this decision. Neither rule passed the advance criteria.

[Independent verifier](../../scripts/continual/steady_sessions_verify.py) · [History analysis](../../scripts/continual/steady_sessions_score.py) · [Every decision](history.json.gz)

## Two balls, same proposed releases

Four setups, two fixed materials per setup, six successive offers per stream. Independently render both acquired movements on all 48 with changing camera images and online encoders. A new preparation precedes each release. The last usable optical estimate from the *chosen* movement is the only information carried into the next decision. Intervene on wrist pose and camera age in setup 0, transient arm response and blade vibration in 1, both in 2, neither in 3. Changes apply to the fourth and fifth drops. At six restore the setup. These are development tests from the same simulator families with matched seeds and new combinations. The 48 drops are clustered and the two material panels are paired.

Use the [CL1931 rule](../cl1931_first_material/README.md) unchanged. Begin broad. If the first apparent rebound ratio on the preceding release reached .58, use rehearsal next. Compare with keeping only the first evidence, the mean, exponential averaging and reversed assignment. Both movements use the ordinary body observer. The history scorer uses the older name `mixed` for the broad movement. Physical material and better actual outcome are diagnostic comparisons only.

| Movement or rule | Soft .54 lifts / floor | Ordinary .62 lifts / floor | All openings / pairs | All lifts at 50 mm / floor |
|---|---:|---:|---:|---:|
| Rehearsal | 2 / 1 | 28 / 24 | 26 / 4 | 24 / 22 |
| Broad | 11 / 9 | 23 / 23 | 34 / 0 | 25 / 23 |
| Latest | 11 / 9 | 25 / 23 | 34 / 2 | 24 / 22 |
| First, mean or exponential | 11 / 9 | 26 / 24 | 34 / 3 | 24 / 22 |
| Reverse | 4 / 2 | 24 / 24 | 27 / 1 | 25 / 23 |
| Actual material | 11 / 9 | 28 / 24 | 35 / 4 | 24 / 22 |

The passive first impact does not count. Each subsequent powered lift requires >50 mm/s upward paddle velocity and 45 mm rise by default. The floor sums each offer's minimum across 13 timing offsets over ±10 ms. No triples. All 96 active branches started. All four no-release controls stayed still. The opening and contact sequence of each played movement were independently reissued including the actual commands, with 100 camera and actuator checks. The additional within-release frozen controls in the results retain their online counterpart's optics and expiry.

## Where the evidence helped

The latest rule classified 47 of 48 observed ratios on the intended side of .58, including all 12 changed and six restored readings. Its single error on ordinary index 8 cost the second lift on 9. Starting broad on the ordinary ball also lost an opening on 0 and a second lift on 6. On the soft ball all four evidence rules stayed broad for all 24 attempts. The first setup still lost all six. Even perfect choice in retrospect gives only 39 total, the same as always knowing which material is in play.

The first-only rule gained three lifts on broad. After removing the best setup its gain was one, while latest tied. Only five of eight initial offers earned a lift. Dropping the best setup cannot make the single displaced opening acceptable. The margin also reverses at 50 mm. The mean measured / issued jerk per speed on the ordinary panel was 411 / 508 for first vs 402 / 472 broad at comparable speeds (20.07 / 26.57 vs 20.17 / 26.78 degrees/s). Rapid turns were 8 / 6 vs 7 / 4. Full 15-interval travel after expiry averaged .037° vs .155° there. All soft broad movements averaged .541° vs .330° for rehearsal. No change to physical play, authorization or launch logic. Improving the movement itself on weak rebounds has higher potential than finer material classification on this panel.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/steady_sessions.py) · [Tests](../../tests/test_steady_sessions.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.steady_sessions rehearsal
.venv/bin/python -m scripts.continual.steady_sessions broad
.venv/bin/python -m scripts.continual.steady_sessions_verify
.venv/bin/python -m scripts.continual.steady_sessions_score
.venv/bin/python -m pytest -q tests/test_steady_sessions.py
```
