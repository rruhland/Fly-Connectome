# Two immediate losses with different contact failures

The [TT1502](../tt1502_spinning_transfer/protocol.json) prior and fixed players made identical opening commands on all 12 games. **Replacing the carried memory changed zero opening commands.** Enabling the existing TT1001 exit correction recovered slot 6 in isolation. Slot 1 still lost.

| Actual opening | Contact offset from center | Forward / vertical exit speed | TT1001 correction | Reversed |
|---|---:|---:|---|---|
| Slot 1, launch 5448 | 75.7 mm | 1.18 / −3.01 m/s | Fault | Fault |
| Slot 6, launch 8975 | 60.5 mm | 3.91 / 1.67 m/s | Legal | Fault |

Slot 1’s assigned 11258 produced no playable feed. On replacement 5448 the contact point was 65 mm below racket center. The ordinary height adjustment was active. The additional correction left the point near the edge and the ball still departed downward at −2.52 m/s. On slot 6 the ordinary height adjustment was inactive. The ball hit the net. With the extra correction the offset fell to 46.1 mm, forward speed rose to 4.08 m/s and upward speed to 1.97 m/s. It cleared the net. Offset is the three-dimensional distance from the recorded racket center to the recorded contact location. [Slot 1](case-01.json) · [Slot 6](case-06.json)

## Matched opening probes

1. Replay each entire recorded opening window from public packets. Compare actual carried memory, the frozen TT994 prior endpoint and that same endpoint with all four shared fields replaced by the TT905 carry endpoint. The latter keeps TT994's right skill and risk fields and the same controller. Clock predictions changed, but the clock adjustment was inactive on every opening for all three memories. All three earned 10/12 by exact command equality.
2. At control ten enable the existing TT1001 correction whenever offered, bypassing the novelty threshold. Test the opposite coefficients separately. It was offered on slots 1, 3, 6 and 9. Reconstruct each arrival natively, render vision anew and reissue both changed tapes to check events and awards. Other openings retain the original movement. The correction earned **11/12** and reversal **8/12**. Only slot 6 exceeded the original TT994 unusual threshold of one, at 1.042. That gate would also score 11 on these same openings. No continued games or update comparison.
3. As a descriptive check, find five [TT1402](../tt1402_prior_memory/README.md) nearest neighbors in each prior archive using onset optics and joint angles. Among 2,978 TT905 approaches, all five nearest succeeded for both losses. Among 192 TT994 approaches, four succeeded for slot 1 and five for slot 6. At least four of five succeeded for every opening in both archives. No actual opening launch ID appears in either archive. The two faults were inspected before the experiment.

[Protocol](protocol.json) · [Summary](summary.json) · [Neighbors](neighbors.json) · [Tests](../../tests/test_tt1535_opening_probe.py)

[TT1535](../../scripts/experimental/tt1535_opening_probe.py) stopped before scoring slot 6 because TT524 detected stale partner context across launches. [TT1536](../../scripts/experimental/tt1536_opening_context.py) retained the first six receipts and isolated each subsequent trial. The [summary](summary.json) CPU field covers the resumed invocation only. [TT1537](../../scripts/experimental/tt1537_opening_neighbors.py) adds the archive comparison. To regenerate from scratch, use a clean copy retaining the protocol without the case files. Existing cases are reused.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1536_opening_context 2
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1537_opening_neighbors
taskset -c 2 .venv/bin/python -m pytest -q tests/test_tt1535_opening_probe.py
```
