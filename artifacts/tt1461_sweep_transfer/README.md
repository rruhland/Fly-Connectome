# A coordinated finish lost two returns on earlier approaches

Stop the [TT1460 sweep](../tt1460_swept_face/README.md). On historical fast wings outside the pilot, the shared finish saved one right-wing fault and displaced three legal returns.

| Wing | Approaches | Prior | Sweep | Saved | Lost |
|---|---:|---:|---:|---:|---:|
| Left | 22 | 4 | 3 | 0 | 1 |
| Right | 14 | 7 | 6 | 1 | 2 |
| Both | 36 | 11 | 9 | 1 | 3 |

The evaluator identified 41 distinct fast-wing prefixes in TT1280 and TT1303. Five were already present in TT1430 and are omitted above. Both methods failed all ten TT1303 wings. For each evaluation, remove matching launch IDs and physical launch fingerprints from TT1460 practice, then select by total legal awards there. No new fitting or action search on the earlier panels. All reissued baseline awards matched. The comparison uses isolated historical approaches with the original movement until control eight.

[Protocol](protocol.json) · [Scores](summary.json) · [Runner](../../scripts/experimental/tt1461_sweep_transfer.py)

Run the tests first from the repository root. The two panel reruns below are independent and use the saved protocols.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 2 .venv/bin/python -m pytest -q tests/test_tt1460_swept_face.py
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1461_sweep_transfer run 2
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1460_swept_face run 2
```

Repeating TT1460 changes its CPU timing field and the hash pinned in TT1461. To repeat both in sequence with fresh timings, start in a clean copy with both new artifact directories absent and run each module with `design` before its own `run 2`.
