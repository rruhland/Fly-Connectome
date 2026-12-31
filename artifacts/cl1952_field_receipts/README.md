# CL1952 · Read one Ready exchange at a time

This is an offline compatibility test for the non-demo reactive desk PAN path in public `real-bouncing@aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91`. The reader has no controller, checkpoint, camera, motor or device interface. It never sends a request. The read-only CLI prints counts and validation failures. Use only local copies of saved records and keep original logs private.

## Run

From the table-tennis repository root with Python 3.10+ the first check requires only the standard library.

```sh
python -I -S -B scripts/continual/field_receipts.py artifacts/cl1952_field_receipts/example/*.json
python -B -m scripts.continual.field_receipts_score
python -B -m pytest -q -p no:cacheprovider tests/test_field_receipts.py
sha256sum -c artifacts/cl1952_field_receipts/files.sha256
```

The score command needs the pinned Git object locally. It reads public blobs as data, regenerates the three synthetic fixtures in memory, checks each read against its source and compares the bytes of inputs, examples and scores. `--record` creates only missing generated files. The test command needs pytest. All 64 tests passed including shortened, corrupted, stale, changed, unacknowledged, repeated, misordered and partial receipts. Final verification took 0.160 CPU seconds and tests took 1.155 on CPU 2. Development is excluded.

## Streaming contract

```python
from scripts.continual import field_receipts as fr

record = fr.load("artifacts/cl1952_field_receipts/example/001.json")
for event in fr.iter_events(record):
    if isinstance(event, fr.Observation):
        pass  # Evaluate the previous forecast against q, then predict.
    elif isinstance(event, fr.Request):
        pass  # The recorded proposal is now available.
    elif event.valid:
        pass  # A receipt now confirms issued, including unchanged holds.
attempt = fr.parse(record)  # End-of-attempt audit only.
```

Use only `Observation` when predicting a proposal. A valid receipt and the next valid measured observation can close an active movement interval. A terminal observation has no proposal or acknowledgment. Discard its pending forecast. `iter_steps` groups those events for analysis, including the terminal observation with two absent fields. `iter_events` yields the current observation even when its later request or acknowledgment is corrupt. Exhaust it for all checks. A late format error raises `InvalidRecord`. Count the rejected record, preserve previous scores and discard staged learning. Never preselect a prefix from a later outcome, including `eligible`.

All time values are seconds relative to the first encoder reading. Camera times are logger host stamps. Processing completion precedes the consuming read. Exposure and transport delay are unknown. The first frame stamp or first exchange start may be negative.

| Field | Meaning |
| --- | --- |
| `Observation.start`, `.time` | Exchange start and measured read. Terminal feedback has no start. |
| `.since_activation`, `.active` | Absent and false throughout waiting. Zero and true at the consuming read where the logged detector accepted release. This flag is unsuitable as evidence for evaluating a new detector. |
| `.q`, `.ref` | Actual encoder position and acknowledged reference **before** this proposal, in calibrated radians. Axis order is shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll. The gripper reference is checked separately and omitted. |
| `.home`, `.limits` | Initial held target and five absolute low/high pairs, intersecting recorded calibrated travel with ±8° from that target. The same reference is held through the activation read. The measured pose may differ under load. |
| `.blade`, `.frames` | Held blade center x,y and major radius in pixels. Each tuple of zero or more frames contains only marks consumed on this read, in side stamp order. Missing marks remain absent. |
| `Frame.stamp`, `.processed`, `.face`, `.ball` | Side host and processing times, blade center x,y and ball x,y,radius in the registered 640×480 view. The origin is upper left with x right and y down. Do not register a second time. |
| `.wrist_stamp`, `.wrist_processed`, `.wrist`, `.wrist_repeated` | Dated optional wrist mark x,y,radius, already rotated to 480×640. Repeated stamps retain their earlier value and provide no new evidence. |
| `.point` | Optional logged optical estimate in metres. Desk x,y are held fixed and z is reconstructed from the side mark. This does not establish range, contact or reward. |
| `Observation.hold`, `.resumed` | Prior completed optical hold and reacquisition flags. Current events appear on the later receipt. |
| `Request.normalized`, `.sensed`, `.chosen`, `.before_write` | Recorded five-axis proposal, sensing completion, choice completion and pre-write clock, including idle reads. The requested increment in radians is normalized × 4.16/(0.8×60). |
| `Receipt.issued`, `.ack`, `.wrote`, `.retained` | Verified target in radians and exchange completion time. Idle has both flags false. Active requires a write or a retained prior verified target and identical saved caps. Rounding tolerance is π/4095 + 10⁻⁸ radians. Actual movement is measured later by q. |
| `.valid` | An endpoint or receipt usable for motor interval review. Partial evidence never qualifies. A substitution or verified gap blocks subsequent intervals in this attempt. A late receipt is invalid. |

The default accepts only the supported native metadata, dimensions, clocks, bounds and event order. Ordinary sample periods are 16–55 ms with named exceptions for unchanged idle and a verified restart. Active exchange timing is checked against 50 ms as well as the recorded late flag. A valid restart cannot supply the missing movement endpoint. Only ordinary endings with measured movement and no recorded interruption, substitution, unpaired batch or timing fault qualify for an offline cross-attempt update. `Attempt.transitions()` keeps good prefixes visible even on interrupted attempts. No update is performed here.

`--partial` or `partial=True` is a separate inspection mode for older public examples. Missing requests and status remain unknown. All intervals and cross-attempt updates are disabled, even if called on a complete record. No automatic fallback is attempted.

## Evidence and limits

| Synthetic fixture | Waiting / active | Frames | Writes / retained | Verified active intervals | Terminal | Eligible |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 001 | 19 / 56 | 40 | 19 / 37 | 56 | Yes | Yes |
| 002 | 20 / 55 | 34 | 15 / 40 | 55 | Yes | Yes |
| 003 | 21 / 54 | 34 | 14 / 40 | 53 | No | No, interrupted |

All three CL1611 and two CL1300 originals fail strict mode and supply zero eligible intervals in partial mode. The separate synthetic examples preserve CL1611 encoder values, references, original marks, acknowledgment and terminal times. Supplied metadata includes invented role and profiles, local vertical estimates, sensing and choice times, output caps, requests reconstructed from issued deltas and inferred write/retention flags. Each repeated wrist exposure uses its first processing stamp. These examples deliberately retain long camera blanks from the source through the final holds. They test receipt handling only. The optical controller could expire earlier.

The eight public Desk 65 activations (51–58) contain 205 active reads, 161 writes, 225 optical rows and two timing interruptions. The public CSV lacks full joint references, native wrists and receipt fields. It cannot be replayed as a complete v3 log. No real trial, independent contact, score per offered release or performance advantage is claimed. Identity, provenance, actual hardware readbacks and full detector and policy replay remain separate checks. Log availability can be selective.

`inputs.json` pins public blobs and local source files. Relevant upstream contracts are `scripts/bouncing/practice.py` (save and replay), `attempt.py` (held reference and local limits), `desk.py` (pairing), `sandbox_stream.py` (write receipt), `bridge.py` (axis order), and `scripts/continual/bounce_pipeline.py` (idle and retention). The CL694 rate comes from the pinned reset tape. No historical artifact or live implementation was altered.
