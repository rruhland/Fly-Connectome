# CL756 · Accounting for the write limit increased lift but failed the comparison

[Protocol and equations](PROTOCOL.md) · [Bounded readout](../../scripts/continual/bounded_response.cjs) · [Motor](../../scripts/continual/bounded_start.cjs) · [Simulation](../../scripts/continual/bounded_start.py) · [Audit](../../scripts/continual/bounded_start_score.py) · [Results](results.json)

**Stop.** The bounded motor gained two pairs over the original centered motor while preserving all previously successful pairs. The same six runs qualified through fourth. The bounded motor lost three pairs and gained two against plain drift. Freezing the joint response reduced the pair count by two. Breaking the correspondence between issued commands and observed axes matched the online pair count. No strong credit for online learning here.

| Same 16 [CL755](../cl755_lift_interval/README.md) starts | Second | Pairs rigid / flex | Through fourth | Active | Zero active | Open | Terminal near Ready | Max-step writes | Measured jerk / speed s⁻² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Center | 8 | 4 / 2 | 6 | 38 | 3 | 7 | 3 | 338 | 693 |
| Drift | 13 | 6 / 3 | 9 | 46 | 2 | 7 | 3 | 339 | 658 |
| Bounded online | 11 | 5 / 3 | 6 | 47 | 1 | 7 | 1 | 404 | 573 |
| Bounded frozen | 10 | 4 / 2 | 5 | 37 | 2 | 6 | 1 | 265 | 665 |
| Bounded rotated | 11 | 4 / 4 | 3 | 34 | 1 | 6 | 1 | 447 | 741 |

Reversals per moving second were 16.2 online vs 16.5 for center. Measured speed increased from 15.1 to 16.6°/s. Post-expiry path increased from 1.16° to 1.44°. Command jerk per speed fell from 1332 to 1175 s⁻² but more commands hit the limit. All drops activated, median first motion 350 ms, no unauthorized writes. The two-second screen cannot establish smoothness or recovery at longer horizons. No follow-up gain sweep, extra single-event runs, hardware or continual transfer claims.

## Did this affect the intended actions?

[Diagnostic](../../scripts/continual/bounded_prefix.cjs) · [Counts](prefix.txt)

Reproduce the centered controller on 48 saved CL751 and CL753 single-event histories. Substitute just one changed write with the old observations and estimate how the displacement of the reference changes along the nominal upward direction. The output rows show contact number, demand class, lead in 30 Hz ticks, reads, more upward, more downward and mean change in nominal reference speed in mm/s. High demand exceeds the magnitude sum over all available eight-count increments plus pending speed in the old model. At 100 to under 167 ms lead the bounded result moved farther upward on 115 of 128 such reads and farther downward on three. The true contact time only selects retrospective bins. This measures intended movement. Blade speed requires a separate test.

Read CL755 for environment and assumptions. About 168.46 Python CPU seconds for the three new arms excluding Node. Mechanism by early_lift. Roster, controls and evaluation by primary.

```sh
node scripts/continual/bounded_prefix.cjs | diff - artifacts/cl756_bounded_response/prefix.txt
for k in 0 1 2 3
do
    python -m scripts.continual.bounded_start "$k"
done
python -m scripts.continual.bounded_start_score
python -m pytest -q tests/test_bounded_moments.py tests/test_lift_interval.py
```
