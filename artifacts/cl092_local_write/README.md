# CL092 · Reducing interference did not improve high returns

[Protocol](PROTOCOL.md) · [Implementation](../../scripts/continual/local_write.py) · [Scores](results.json)

**Stop this estimate of reliability.** On the same older 18 high arrivals, local writes lost one legal win on the separate practice retention probes versus five lost with global writes. But local chose just four legal returns on the new inputs in the two transfer directions. The frozen predictor made five and optical nearest made eleven. The practice history itself impaired selection.

| Selector | CL048 to CL064 | CL064 to CL048 | Total reliable | Mean legal across reordered inputs |
|---|---:|---:|---:|---:|
| Local | 2 | 2 | 2 | 4.46 |
| Global updates, same prior | 3 | 2 | 2 | 4.63 |
| Global throughout | 3 | 2 | 1 | 4.00 |
| Frozen or reset | 3 | 2 | 1 | 5.00 |
| Original | 2 | 1 | 0 | 3.00 |
| Nearest | 6 | 5 | 2 | 11.00 |
| Cold | 7 | 5 | 3 | 10.46 |
| Wins only | 2 | 2 | 1 | 4.58 |
| Faults only | 3 | 2 | 1 | 4.63 |

Each row uses the original direct action and 61 demonstration transfers as in CL090. The first two score columns count legal high returns out of ten and eight. Reliable requires all nine vertical shifts. The 24 reordered trials per direction are sensitivity checks on the same shots. Reversing the two small panels cannot establish replication. Training and probes used the earlier practice panels only. No CL087 or CL088 evaluation outcomes were used here.

Each recorded trial updates only the corresponding action's success fraction. Start with half a count for each result and a successful pseudo-observation weighted by similarity to the movement's source shot. A Gaussian in CL063 flight features assigns weight at most one. Its width is the median pair distance in the training set. Cold skips those trials, uses unit width and still has the original demonstrations. Fully pooled ignores distance for both practice and subsequent writes. All test writes observe one selected return, and no stability labels. Reissuing the same action on a previously practiced state checks retention only. The reused historical trajectories cannot change later inputs.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.local_write
.venv/bin/python -m pytest -q tests/test_local_write.py
```
