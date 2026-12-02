# A reactive far opponent for natural fixed-stock rallies

Trying a different reachable shot **before** the far paddle strikes recovered six legal openings in the same twenty stationary assignments where the fixed-request opponent delivered fourteen. The reactive player delivered **20/20 paired openings** and **12/12 fresh mixed openings**. All six recoveries on the paired panel used explicit core alternatives. The policy did not merely center every ball. Across both panels, sixteen of 32 legal deliveries physically crossed proven outer-sector patches, including both wings, high, and forward-low. [All native points and attempted alternatives](stationary.json.gz) · [Sealed assignment and input hashes](protocol.json)

## What changes and what stays fixed

At each actual new far reception, the opponent independently draws an exponential-race sector order. First-choice weights are 26% core and 18.5% each left, right, high and forward-low. Conditional on sector, it takes one new continuously jittered TT261 target from stock-support anchors. Opening seeds and subsequent reply seeds are separate. It tries these options in order in the isolated native planner, up to five per planning stage, sharing the same forecast of the current far incoming ball. No optional TT261 extended search runs. It chooses the first prospectively verified physically feasible stroke. If no option succeeds, the actual far failure is retained. Once an option is selected it cannot switch sectors, even during subsequent pre-impact bounce refreshes. The reactive policy may select a later option now rather than waiting for a previously unavailable first choice to become feasible at a later native stage. It makes no changes to the learned arm, its cameras or encoders, native forces, table, or referee. The opponent does not read near policy choices, later ball events, or scored outcomes when planning. [Implementation](../../scripts/experimental/tt263_reactive_opponent.py) · [Fixed-request comparator](../tt261_sector_opponent/README.md)

The draw validator observes the first independently drawn target. Every physical reception record separately retains the full permutation, failed prospective checks, selected sector and index, commitment time, and selected target. The delivered record keeps the same metadata. The evaluator grades the actual ball path against the chosen sector's timed witness, independently of the planner forecast. A physical contact before the expected plane can truncate that incoming trace. It is reported separately and not counted as a confirmed sector crossing. Legal bounces and arm scores remain the real native outcomes regardless of what the forecast predicted.

## Match physical delivery and measure sector coverage

| Stationary panel | Legal opens | Actual core | Actual left / right / high / forward-low | Unobserved due to early touch | Legal alternatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 same starts and first goals | 20/20 vs 14/20 fixed | 10 | 5 / 2 / 0 / 3 | 0 | 8 |
| 12 new starts, natural mixed first choices | 12/12 | 5 | 0 / 4 / 2 / 0 | 1 | 3 |

Twelve of the twenty paired points reproduced the entire fixed-request event tape. All six reissued fixed non-deliveries converted through an explicit core alternative. Two other paired points substituted on a first request the fixed planner had eventually delivered. One forward-low first target produced left, and one high first target produced forward-low. In the paired panel none of four opening high first choices remained high. In the fresh panel, two of three opening high first choices did remain high, and all three opening right first choices remained right. These conditional results are as important as the win in total delivery. Across both panels, support reached x = −.410 and +.411 m and z = .934 to 1.175 m in outer sectors at the verified impact planes. The paired panel produced four occupied actual sectors and an entropy-equivalent 3.35 evenly represented sectors. The mixed fresh panel produced three confirmed sectors and an effective 2.82. This is broad relative to inner core, but distribution is uneven and depends on the actual incoming ball.

The table includes every assigned start. Across both panels there were 36 issued physical-reception portfolios. The four extra later portfolios followed incidental stationary blade contacts that did not supply a legal far feed, and none counts as a successful delivery. The paired records contain 19 candidate rejections over the five contextual target checks and two empty far windows. The marginal selection and actual-support matrices retain those no-solution phases. Prospective shots were mechanically screened, not played against an unrecorded near actor to pick their winners. The paired commissioning used 18.76 process CPU seconds versus 15.79 in the fixed comparator, and fresh mixed commissioning used 8.08 seconds. These are small stationary diagnostics, not a forecast of extended game length.

For actual active encounters, use an all-assigned action-only trace after the full panel has finished. It runs without the learner, checks original native events, physical placements, and score, and then records each actual offered path. [Active native auditor](../../scripts/experimental/tt263_reactive_native_audit.py)

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.experimental.tt263_reactive_commission run
python -m scripts.experimental.tt263_reactive_commission report
python -m pytest -q tests/test_tt263_reactive_opponent.py
```
