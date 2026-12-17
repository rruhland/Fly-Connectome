# CL393 · The first drops left little room for a better body estimate

[Plan](PROTOCOL.md) · [Wrist simulation](../../scripts/continual/probe_drop.py) · [Failure recording](../../scripts/continual/probe_drop_failures.py) · [Scoring](../../scripts/continual/probe_drop_score.py) · [Results](results.json)

Take the full calibration or its four-tick prefix from the first CL392 game of each panel. Both games ended in arm faults. The relevant information came from a deliberate movement at the start, before the attempted return. The motor readout thereafter had no access to the delivered reference. No new calibration, bounce practice or wrist adaptation. Use the ordinary paddle and a single gripper RGB camera on eight separate two-second first drops under two new physical profiles, retaining the two command changes. The direct five-joint servo is shared. CL316 still supplies an engineered rise goal, steering rule and centered starting pose. This is a test of transferred motor correction only.

| Mapping | Verified flights | Full drops | Median first drift mm | Median first rise mm |
|---|---:|---:|---:|---:|
| None | 43 | 8 | 10.51 | 136.30 |
| Four table readings | 43 | 8 | 10.35 | 133.35 |
| Full table memory | 44 | 8 | 10.81 | 143.23 |
| Other arm change | 36 | 6 | 11.33 | 129.18 |
| Exact supplied | 44 | 8 | 9.55 | 138.68 |

**Failed.** Gains of zero and one by sign and smaller first drift on just 3/8. The supplied map also added just one flight. The first different action under carry was at tick 3–9. The release horizon censored every primary condition. The extra flight at the horizon does not establish better stability or faster learning.

The deliberately wrong transfer on seed 31893004 failed the independent clearance check. Racket and table overlapped by 1.57 mm at sample 898. Its four raw flights receive zero credit and first drift receives the missing value penalty of 200 mm. The other 39 trajectories passed clearance and independent bounce counts. All 40 had exact public control reissue and independent native RGB reconstruction. This is a simulation warning about wrong calibration. No hardware trial.

Use CL161 settings. Run `python -m scripts.continual.native_batch probe_drop 0 1 3`, `python -m scripts.continual.native_batch probe_drop_failures 2` and `python -m scripts.continual.probe_drop_score`. The original validator stopped at the nonpositive clearance. Slot two was rerun with a recorder that preserves an invalid trial separately from verified trials. The decision rule did not depend on the wrong-transfer arm. 261.90 worker CPU seconds excluding the interrupted slot. Across 4,757 calls, controller p99 .921 ms, camera plus controller p99 41.87 ms, 3,425 missed periods with rendering. No real-time hardware inference claim.
