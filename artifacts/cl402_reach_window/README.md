# CL402 · How much does acting early buy?

[Plan](PROTOCOL.md) · [Correction](AMENDMENT.md) · [Teacher](../../scripts/continual/reach_window.py) · [Score](../../scripts/continual/reach_window_score.py) · [Evidence](results.json)

Replayed every low descending reply after an opening on the CL384 frozen history. Eight of nine were lost. For each ball a diagnostic teacher uses the actual future bounce projection to construct the same 24 proposals at three onset times. An alternative counts only with matching delivery and clear sampled prefix. One proposal changed the rival event. Stability requires nominal success and both ±1 mm tests. These are counts of distinct previously lost balls.

| Start | Contact | Legal | Stable | Stable on four shared second shots |
|---|---:|---:|---:|---:|
| Previous arm shot lands legally | 8 | 3 | 2 | 0 |
| First inward observation | 3 | 2 | 2 | 0 |
| Normal trigger | 2 | 0 | 0 | 0 |

The earliest start anticipates the opponent before it strikes. On the four shared failures it gives 12–18 ticks of extra travel, compared with 3–8 at the first inward observation. Respectively 15, 5, 4 and 8 of 24 proposals on 8606, 12473, 7391 and 7795 made contact with maximum time. At both later starts none touched. Even with anticipation none returned legally. Neither continuation criterion passed. This bounds what this teacher found and leaves open other movements.

Three previous faults had stable returns across the union of start times. Full replay checked 14212 and 6132 on first inward observation, 12339 at prior arm receipt and the previous win 10328 on first observation. All reproduced the rival contact and delivery with no sampled clearance violations. This is a feasibility diagnostic with future information. It supplies no policy result.

Use CL161 settings with `python -m scripts.continual.native_batch reach_window_capture 0 1 2 3`, then repeat with `reach_window_trials` and `reach_window_verify`. Finish with `python -m scripts.continual.reach_window_score`. Final runs used 204.55 worker CPU seconds across capture, 583 branches and full replay, excluding development. [Tests](../../tests/test_reach_window.py)
