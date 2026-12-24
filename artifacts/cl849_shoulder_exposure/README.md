# CL849 · The shoulder reversed when no neighboring joint had a comparable approach

[Registered audit](PROTOCOL.md) · [Analysis](../../scripts/continual/shoulder_exposure.py) · [Counts and histories](results.json) · [Tests](../../tests/test_shoulder_exposure.py) · [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65)

**The shoulder concentration remains unexplained.** All six R8 reversals in [CL848](../cl848_hold_risk/README.md) followed negative shoulder movement. Elbow and wrist had more opportunities in that direction overall, yet neither had an equivalent movement at any of the six reads. The matched comparison therefore has no reversal evidence with which to isolate a joint effect.

## Exposure

Count an opportunity when the previous encoder change was at least two counts (about .176°) in magnitude and a subsequent reading exists in the same activation. A reversal requires at least two counts the opposite way on that very next read. R8 has 197 intervals across eight activations, 189 with a previous interval. Counts below are events / opportunities. A hold requires identical shoulder, elbow and wrist targets at consecutive selections. Repeated writes can include changes on other axes.

| R8 prior movement and current selection | Shoulder | Elbow | Wrist |
|---|---:|---:|---:|
| Negative, all | 6/32 | 0/45 | 0/36 |
| Negative, changed | 3/20 | 0/35 | 0/27 |
| Negative, held | 3/12 | 0/10 | 0/9 |
| Negative, held with write | 1/6 | 0/3 | 0/4 |
| Negative, no write | 2/6 | 0/7 | 0/5 |
| Negative, final write onward | 1/2 | 0/1 | 0/0 |
| Positive, all | 0/22 | 0/25 | 0/21 |

Only one R8 event was at or after the final write. Five of eight activations supplied events, with two on 56. On two events (53 and 57) the selected shoulder change opposed the incoming movement. Both plus late 56 had passed the updated target in the direction of travel. Three events in 17 negative shoulder opportunities had neither condition. Adjacent intervals share readings. Do not treat them as independent trials.

## Immediate histories in encoder counts

Changes are newest first. Gap is current command minus measured position. Peer increments precede the indexed outcome. Times are relative to the first active read. Interval indices start at zero.

| Activation / interval | Read ms | Shoulder before → after | Prior elbow, wrist | Three shoulder command changes | Gap | Current selection |
|---|---:|---:|---:|---:|---:|---|
| 51 / 8 | 266.69 | −4 → +2 | 0, −1 | 0, 0, +1 | 0 | Hold with write |
| 52 / 8 | 266.39 | −5 → +2 | 0, 0 | 0, +1, 0 | −3 | No write |
| 53 / 23 | 766.98 | −2 → +6 | +5, +6 | +2, +2, +3 | +10 | Changed |
| 56 / 7 | 232.87 | −2 → +3 | +2, 0 | −4, −4, 0 | −9 | Changed |
| 56 / 23 | 766.15 | −2 → +2 | 0, 0 | 0, 0, 0 | +3 | No write |
| 57 / 16 | 532.87 | −3 → +2 | +10, +2 | +1, +1, +2 | +9 | Changed |

51 reached its goal and 52 remained three counts short. Both had a recent one-count command adjustment toward the subsequent motion. The next reads arrived 33.41 and 33.73 ms later. Delayed response, load or coupling, and sample resolution remain plausible. Every event has at least one increment of exactly two counts. Requiring both magnitudes ≥3 as a one-count sensitivity check leaves zero events on 18 negative shoulder, 34 elbow and 25 wrist opportunities. This shows sensitivity to the measurement boundary without estimating noise or disproving motion.

## Simultaneous comparisons

Match each shoulder opportunity within its exact read to elbow or wrist. Add requirements cumulatively. A single shoulder reading can give two pairs.

| Requirement | All reads / pairs | Held reads / pairs |
|---|---:|---:|
| Same material direction | 27 / 45 | 8 / 12 |
| Same magnitude bin, 2–3 or ≥4 | 15 / 22 | 6 / 8 |
| Same sign of current change | 10 / 12 | 6 / 8 |
| Same signs of two preceding changes | 6 / 7 | 4 / 5 |
| Same gap sign | 6 / 7 | 4 / 5 |

No discordant pairs at any step. All eight contributing activations tied at the first step, four at the last. Holds had five then three contributors. All leave-one-activation-out differences are zero because the matched sets exclude every event. These zeros cannot establish equal responses.

Earlier R7 used a different controller. Its ten activations had 198 intervals, 188 with preceding readings. Negative opportunities gave 1/30 shoulder, 0/52 elbow and 0/33 wrist. The only event, 47/15, followed −2 by +3 under a hold with no write. Its neighbors moved +4 and +6. None of 51 same-direction pairs or 13 fully matched pairs contained an event. The original logs contain neither independent mechanical measurements nor enough comparable late movements to determine a physical cause or safe wait.

Reproduce with the pinned public object available locally. About .019 Python CPU seconds excluding tests. Three checks passed.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.continual.shoulder_exposure
.venv/bin/python -m pytest -q tests/test_shoulder_exposure.py
```
