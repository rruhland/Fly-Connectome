# CL1875 · Soft hits and recovery

**One drop earned zero under the consecutive-power rule and then produced five powered lifts without dropping the ball.** This makes a difference for learning from a mistake. Keep the original powered streak and also measure what the learner did after it broke.

![Continuous rises and blade speed on the two replication drops with strong recoveries](continuation.png)

After the [replication](../cl1872_entry_repeat/README.md), reissue the complete landing and combined commands on those 24 drops and on all [96 development drops](../cl1869_cycle_entry/README.md). Check both players' nominal contacts, rise counts and all 13 powered timing grades. For each drop separately hold the arm at its original reference for the entire scored motion, through the same physical time window without an early camera cutoff. That passive counterfactual has no new movement or contact permissions. It controls for the initial release and natural rebound, while prior lifts still influence the active arm's later returns.

Exclude contact one throughout. Stop counting at expiry or the first rise under 45 mm. **Primary** also stops at the first upward blade speed of 50 mm/s or less. **Active** awards every contact over that speed in the continuous elevated flight, skipping softer contacts. **Extra beyond passive** counts the additional active hits after a soft one, only at contact indices beyond every continuous 45 mm rise on the held arm. The last column also requires speed above 100 mm/s on the extra hit.

| Panel and arm | Primary | Rises | Active | Active floor | Extra beyond passive | Extra above 100 |
|---|---:|---:|---:|---:|---:|---:|
| Development, still | 0 | 65 | 0 | 0 | 0 | 0 |
| Development, landing | 150 | 160 | 152 | 143 | 2 | 2 |
| Development, combined | 162 | 177 | 166 | 153 | 4 | 2 |
| Replication, still | 0 | 26 | 0 | 0 | 0 | 0 |
| Replication, landing | 43 | 46 | 45 | 45 | 1 | 1 |
| Replication, combined | 41 | 52 | 49 | 47 | 7 | 7 |

Minimum active scores sum the lowest result per drop over 13 arrival offsets within ±10 ms with unchanged commands. On 187217, 32 mm/s was followed by three lifts at 141–200 mm/s. On 187218, 14 mm/s was followed by five at 114–211 mm/s. With the arm held still both balls reached only two rises above 45 mm. Six of the seven extra combined hits beyond passive survived at the stricter speed threshold even summing the minima per drop.

All eight extra combined hits on the new panel occurred in those two releases on the same setup. Removing them reverses the advantage. This measurement was motivated by these examples. It supplies neither independent replication nor evidence that the learner can detect recovery from its own cameras. The new controller also had greater measured jerk and after-stop travel. Treat recovery as an auxiliary training and evaluation question without changing the original score. All contact data are evaluator only. CPU 31.87 s plus [chart](../../scripts/continual/flight_support_plot.py).

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/flight_support.py) · [Tests](../../tests/test_flight_support.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.flight_support
.venv/bin/python -m scripts.continual.flight_support_plot
.venv/bin/python -m pytest -q tests/test_flight_support.py
```
