# CL721 · A different orange object could inherit the release

[Protocol](PROTOCOL.md) · [Gate and challenges](../../scripts/continual/identity_gap.py) · [Audit](../../scripts/continual/identity_gap_score.py) · [Evidence](results.json) · [Tests](../../tests/test_identity_gap.py)

**Supersede CL717 alone for further simulation.** The original gate accepted a different descending orange image after the held original was hidden. This occurred with an empty patch and with a finger-colored cover. The independently discovered counterexamples fired at 100 and 133 ms on both camera placements, for eight of eight combinations. They are excluded from the fresh counts below.

| Six fresh seeds across two camera placements | False on 60 non-releases | Premature / 48 | Before encounter | Late | Missed entirely |
|---|---:|---:|---:|---:|---:|
| CL717 positive clearance | 36 | 0 | 44 | 4 | 0 |
| Plus observed continuity | 0 | 0 | 42 | 4 | 2 |

Both misses came from the same aborted lowering and release, seed 72105 on each rig. The median lead among accepted releases was 33 ms. Removing 36 false starts cost two releases. This is a safety screen on **simulated** challenges. No observed physical false activation rate, contacts or intervention.

Starting at each stable pause, check the time since the last near-stationary mark and the first resolved displacement in each view. Reject unexplained jumps, large lateral departures, disagreement in observed onset and prolonged gaps. The assumed envelope permits 14 m/s² acceleration, 20 ms uncertain onset, the known ball diameter and 3 mm localization error. A failed first clearance vetoes this offer. This is an explicit visual guard and a fresh offer requires reinitialization after a veto.

The artificial second object is composited sharply into decoded images, initially 50 or 27 mm below the original with 0 or 8 mm lateral shift. The cover is rendered on each exposure sample. Sharp borders, simple fingers and known object scale are favorable conditions. A replacement that follows an indistinguishable path during occlusion cannot be reliably detected from these images. Independent adversarial review by release_challenge. Do not enable hardware.

Run in the CL711 environment. Known trials are indices −1 and −2. About 162.29 Python CPU seconds. The score reads the saved observations.

```sh
for k in -1 -2 0 1 2 3 4 5
do
    python -m scripts.continual.identity_gap "$k"
done
python -m scripts.continual.identity_gap_score
python -m pytest -q tests/test_identity_gap.py
```
