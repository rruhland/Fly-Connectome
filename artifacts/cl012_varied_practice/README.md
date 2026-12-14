# CL012 · Varying incoming height during practice did not expand stable coverage

[Protocol](PROTOCOL.md) · [Results and hashes](results.json) · [Practice](../../scripts/continual/varied_practice.py) · [Audit](../../scripts/continual/varied_report.py)

Each teacher spent 96 native evaluations per training arrival around TT2051. The [TT2310](../tt2310_rapid_practice/README.md) nominal control evaluated four rounds of 24 strokes on one ball. Varied and tied each evaluated four rounds of eight strokes on three heights. Tied retained award bits and win quality but assigned equal cost to faults. Compared with [TT2215](../tt2210_wide_access/README.md), this uses smaller training offsets, equal rollout budgets and a disjoint transfer evaluation. The nominal curves were reused, the original 34 × 15 award and shift comparisons checked, and all varied choices reconstructed.

The counts below are nominal / also legal through ±1 mm / also legal through both ±0.5 and ±1.5 mm. Each triple requires the same commands throughout. The last four perturbations were withheld during practice. Each teacher contributed 14 adjustments. Coverage permits the best eligible adjustment in hindsight including unchanged TT2051, except on the source itself where we score just its own adjustment.

| Method | Own 14 | Other training launches / 14 | TT2280 / 10 | TT2290 / 10 | Later combined / 20 | Fast subset / 16 |
|---|---|---|---|---|---|---|
| Nominal | 9 / 3 / 1 | 6 / 3 / 0 | 4 / 3 / 3 | 7 / 2 / 1 | 11 / 5 / 4 | 9 / 4 / 4 |
| Varied | 4 / 2 / 1 | 5 / 2 / 1 | 5 / 3 / 2 | 5 / 2 / 1 | 10 / 5 / 3 | 8 / 5 / 3 |
| Tied | 3 / 1 / 0 | 5 / 3 / 3 | 4 / 3 / 3 | 4 / 2 / 2 | 8 / 5 / 5 | 6 / 5 / 5 |

Varied gained one later paired win on a faster arrival and displaced one on a slower arrival. It lost one stringent win. Nominal already found six own solutions within its first 32 proposals. The varied teacher found four nominal solutions in its 32 proposals. Different population and elite counts also affect search. The earlier study used the same first eight draws but a larger population for each later update.

A single adjustment selected from outcomes on other training launches produced 2 / 0 / 0 later for nominal, 1 / 0 / 0 for varied, 3 / 3 / 2 for tied and 5 / 3 / 3 for unchanged TT2051. Detailed fault grades did not add paired coverage. Tied had the highest stringent coverage with hindsight but the lowest nominal coverage. Stop this optimization family. No live player changes or streaks.

The two new searches shared identical batches when possible. New work required 2,208 training and 1,778 grading simulations across all arrivals. The 171 CPU seconds include native setup. These are historical single-stroke replays on 11 training and 19 later launch IDs. Speed uses the public estimate of at least 4 m/s toward the player at commitment.

## Reproduction

Run the audit and tests from the project root. For optional native recapture run the training phase through completion before grading. Use four available logical cores.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.varied_report
.venv/bin/python -m pytest -q tests/test_varied_practice.py
```

```sh
for stage in train grade; do
  for slot in 0 1 2 3; do
    .venv/bin/python -m scripts.continual.varied_practice "$stage" "$slot" &
  done
  wait
done
.venv/bin/python -m scripts.continual.varied_report
```
