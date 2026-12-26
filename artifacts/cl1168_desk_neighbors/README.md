# CL1168 · Check which simulated drops resemble a saved camera log

[Protocol](PROTOCOL.md) · [Local report](../../scripts/continual/desk_neighbors.py) · [Verification](../../scripts/continual/desk_neighbors_score.py) · [Results](results.json) · [Tests](../../tests/test_short_margin.py)

Run from this branch with the published [Desk 65 Git object](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) available or supply the path to a saved optical export. No camera or motor connection. Each activation ID needs contiguous rows in original order. Include id, frame_ms, read_ms, dx_r and gap_r, using the held radius as scale and the host activation as time zero. Leave missing marks blank.

```sh
python -m scripts.continual.desk_neighbors
python -m scripts.continual.desk_neighbors path/to/optical.csv --adjacent --json
```

Find the first two confirmed visible lows after activation. Compare the interval, signed lateral displacement and visible rise with each [CL1164](../cl1164_short_margin/README.md) wide reference. Allow at most 32 ms and one ball radius in each image measurement. The closest example can be outside those tolerances. JSON includes differences from it. The adjacent option also requires consecutive valid marks no more than 50 ms apart around each low. Only comparison profiles from wide select the simulated releases. Use each selected seed once with its own ongoing history for every controller, even if the new controller changes the timing or fails. This guards against selecting only favorable results.

**Published log.** Reproduced all archived closest examples, distances and match lists. Six of eight activations selected 12 distinct releases. The 128 ms interval on 55 and the combination of timing, displacement and rise on 57 had no close example. Requiring adjacent observations also removed 52, leaving five activations and ten distinct simulated releases.

| Fixed subset | Powered seconds | Pairs | Powered hits | Hits requiring adjacent observations |
|---|---:|---:|---:|---:|
| Wide and startup | 7 | 0 | 7 | 6 |
| [CL1165](../cl1165_fast_flights/README.md) mean, lower and fixed | 7 | 0 | 7 | 6 |
| [CL1166](../cl1166_linked_impacts/README.md) linked and initial | 7 | 0 | 7 | 6 |
| [CL1167](../cl1167_mount_reserve/README.md) grip | 7 | 1 | 10 | 9 |
| Grip plus last velocity | 7 | 0 | 7 | 6 |

Each entry applies to each individual controller listed. The three extra hits all came from 116417, matched to activation 53. Removing that simulated drop eliminates the gain on this subset. The remaining five extra hits on the full roster came from outside the selected subset. Similarity does not establish physical equivalence or measure the probability of real success. Only activated real trials are available, and a drop without two visible lows cannot match.

Run `python -m scripts.continual.desk_neighbors_score` to reproduce both comparisons. Python CPU 0.25 seconds.
