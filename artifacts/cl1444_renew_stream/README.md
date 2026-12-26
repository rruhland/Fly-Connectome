# CL1444 · Replaying the repeated pitch forecast from Ready v3 records

[Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/renew_stream.py) · [Scorer](../../scripts/continual/renew_stream_score.py) · [Results](results.json) · [Tests](../../tests/test_renew_stream.py)

**All 517 late pitch commands matched after the scorer applied the separate absolute limit.** The prior one-period reader matched 151. All 45 first renewals matched. Across the 38 attempts where the controls differed, the first changed increment also matched every time. This checks reconstruction on saved movements. No commands were sent and no new behavior was tested.

## How to read a saved session

Use a directory of ordered non-demo numeric Ready v3 JSON files from one arm and clock session. Include the activation, camera marks, survey, wrist availability times, joint readings, references and receipts. Keep the profile outside that directory.

```sh
python -m scripts.continual.renew_stream saved_drops --save arm.json
python -m scripts.continual.renew_stream later_drops --resume arm.json --save later_arm.json --json
```

The output gives proposed increments for three pitch joints in encoder counts relative to the recorded reference, with actual recorded increments alongside. The reader knows the held reference only. It lacks the absolute hardware envelope and makes no release decision, physical verification or safety assessment. The JSON field `renewed` carries the estimated horizon and period in 30 Hz exchanges, the current optical count and the last count that came due. Counts reflect estimated approaches. They do not verify contacts.

The reader inherits CL1399's opening and first revision. It continues tracking the latest valid camera forecast and counts a new approach when the previous estimated crossing has passed, the new estimate is over five 60 Hz ticks later and neighboring joint readings support the old crossing. After two observed transitions it starts renewal on the first due proposal. It adds a period of 60 times downward approach speed divided by 9.81, clamped to 3–12 exchanges. Each newly observed count supplies its own deadline before adding another period. Historical receipts drive both proposals and profile updates. Incomplete records cannot update persistent memory.

## Matched reconstruction

Use the same [CL1442](../cl1442_renew_motion/) online recordings in all controls. Each history has 32 simulated releases and four inactive waits. Only the numeric export goes into the reader. Grade afterward against issued commands, applying the simulator's untrimmed position limit independently.

| Match count | Livelier CL1434 | Original CL1420 |
|---|---:|---:|
| All proposals before the separate limit | 803 / 900 | 544 / 702 |
| All proposals after the limit | 899 / 900 | 700 / 702 |
| First renewed proposal of each attempt | 21 / 21 | 24 / 24 |
| Renewed, before the separate limit | 263 / 303 | 151 / 214 |
| Renewed, after the limit | 303 / 303 | 214 / 214 |
| Same late times, one-period control | 66 / 303 | 85 / 214 |
| Same late times, frozen arm response | 248 / 303 | 164 / 214 |
| All decisions on opening releases | 129 / 129 | 91 / 92 |

No omissions, extra proposals, excluded decisions or disagreements on renewal count. Largest renewed clock error below 1.6 × 10⁻¹¹ exchanges. The separate limit changed 96 and 156 proposals. Maximum observed step was eight counts and maximum relative position was 34. All three discrepancies preceded renewal, on 142006 in CL1434 and 142001 and 142032 in CL1420. Each differed by one count. Initial ratios differed by at most .00062 while original horizons agreed within 1.1 × 10⁻¹¹ exchanges. Both evolving readers made the same errors.

All waits stayed inactive. All active histories expired. Masking ball marks after 200 ms of activation kept each earlier proposal intact and left 304 proposals per panel, none later than 320 ms. The 120 ms expiry and gap handling remain unchanged. Mid-session save and restore reproduced all subsequent reader proposals and profiles.

**Persistence caveat.** CL1420 movement 142017 repeated the 55 exchanges of 142015. Encoder and command displacements matched, but subtracting the exported start times left up to 2.84 × 10⁻¹¹ ms difference in elapsed times. The exact fingerprint rule treated these records as distinct. CL1442 skipped the second write. The offline reader retained one extra movement and 25 updates, changing the largest coefficient by .004666 and the three arm response inputs by +.000154, −.001640 and +.000047. This difference persists after saving. There was no later activation in that room. The inputs used during all graded releases agreed within 3.4 × 10⁻¹⁶. Exact duplicate rejection remains in place across restarts.

Rebuild with `python -m scripts.continual.renew_stream_score` and run `python -m pytest -q tests/test_renew_stream.py`. Five tests passed. Final scoring CPU 5.08 s including imports.
