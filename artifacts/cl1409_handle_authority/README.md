# CL1409 · How early does steering matter?

[Protocol](PROTOCOL.md) · [Branches](../../scripts/continual/handle_authority.py) · [Results](results.json)

Use the CL1408 starts with unchanged later camera decisions and expiry. For each start take the best consecutive powered count among 17 bounded adjustments, including the unchanged sequence. Allow ties to favor lower mean squared pitch acceleration. This tests hindsight opportunity under a restricted intervention. An altered movement could change the camera images and decisions.

| Common pitch change starts at | Total hits repeat / fresh | Of 16 misses recovered with earlier wins intact | Also powered |
|---|---:|---:|---:|
| Original | 32 / 23 | 0 | 0 |
| Activation | 35 / 31 | 10 | 5 |
| Two exchanges later | 35 / 29 | 10 | 4 |
| First optical revision | 32 / 26 | 2 | 0 |
| Estimated second impact | 33 / 25 | 2 | 1 |

Base and roll never improved powered counts. One early roll change recovered an unpowered contact. Even choosing early pitch by outcome moved only three misses within 60 mm of center. The best early pitch selections reduced mean squared issued pitch acceleration from 12.75 to 9.37 and 13.84 to 9.55 counts²/exchange⁴. Mean per-axis travel after eight exchanges fell from 41.5 to 32.2 and 38.6 to 25.1 counts but final displacement rose from 16.6 to 18.6 and 18.5 to 20.3 counts. These are command costs only. The next question is what can be predicted before the drop when releases vary.

Run `python -m scripts.continual.handle_authority`. CPU 2.52 s plus 2.25 s for the first run without cost output, excluding builds.
