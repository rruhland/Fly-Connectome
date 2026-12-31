# CL1972 · Try the learner offline

Copy **[ready-kit.pyz](ready-kit.pyz)** (740 kB) to a separate folder. It needs standard Python 3.10+ only. Leave the attended checkout and its checkpoint alone. The kit has no device interface. It reads synthetic examples or your explicit local copies of saved numeric records. It cannot drive the arm or establish that a ball has left a hand.

## Try it before using any logs

In that folder on Windows, run these commands. Replace `py -3` with `python` where appropriate.

```powershell
py -3 -I -S -B ready-kit.pyz demo
py -3 -I -S -B ready-kit.pyz demo --through 4 --save my-demo.json
py -3 -I -S -B ready-kit.pyz demo --resume my-demo.json
py -3 -I -S -B ready-kit.pyz review --compare my-demo.json
```

The full demo should show **30 simulated powered returns online, 14 with broad frozen and 33 with fixed quick**. The first four offers give three updates. Resuming starts at offer 5 and gives 21 more returns. The last command compares the saved choice with broad on three synthetic Ready records. Expect 8/22, 11/15 and 11/15 changed proposals, with the third record interrupted. [after-04.json](after-04.json) is an equivalent saved state. Only `--save` writes a file and it requires a new filename. A demo checkpoint works only with this kit.

## Review an existing Ready recording

Use copies of the numbered drop JSON files from the local `runs/ready` folder of [real-bouncing at aa3cc1b](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/practice.py). Keep these private. No launcher, connection, new recording or manual survey is needed. Replace the example filenames with yours.

```powershell
py -3 -I -S -B ready-kit.pyz review drop1.json drop2.json
py -3 -I -S -B ready-kit.pyz review --compare my-demo.json --json drop1.json
```

- The [strict reader](../cl1952_field_receipts/README.md) expects non-demo v3 desk PAN with pause2 and react1. It checks six-axis joint receipts, five-axis requests, camera availability, reference continuity and event order. A rejected file returns exit code 2. Preserve the original. There is no fallback for waiting files, clips, Desk CSV extracts, missing acknowledgments or older profiles.
- Check cue time relative to the recorded activation, the largest opening pitch step and first measured pitch movement. The simulated motor practiced steps up to eight nominal counts and travel up to 34 from Ready. Missing views, stale evidence, a hold, excessive steps and interrupted timing can leave few comparable proposals. A retained reference can still be followed by movement.
- Each record starts afresh. The observer reads registered camera marks, measured angles and the current reference before seeing the logged request or acknowledgment. Only the actual receipt advances its rate. Both alternatives stay frozen. The recorded PAN action cannot earn credit for either candidate. The comparison counts different rounded proposals on shared reads. Later observations still belong to the original movement.
- JSON timing triples give median, p95 and maximum milliseconds. Host stamps exclude unknown exposure age. Pitch movement means over half a nominal count in either direction relative to the activation reading. Per-axis times start at each first changed target. Null indicates insufficient evidence. No contact, added energy, physical lift, safe stop or missed-offer rate follows from these records. This is an observer check and omits the full Reactive 8 replay.

## Reproduction evidence

The demo uses [CL1963](../cl1963_field_context/README.md) campaign 0 with an arm change after offer 4 and restoration after 8. It replays 12 saved simulations per motor. All 60 reads per offer include the original public measurements and simulated receipts. Synthetic v3 fields supply the gripper, bounds, caps, intermediate clocks, idle flags and metadata. The registered marks are a moving-camera proxy. Each motor's own simulated action affected later views when its tape was generated.

Choose one of three learned direct pitch readouts before opening each tape. Pan and roll increments stay zero. Every proposed step must match the simulated receipt. Update the preference from up to 15 enabled exchanges of optical and measured joint evidence. Offers 2 and 6 lacked a cue. The learner switched from broad to quick after offer 1 and stayed there. Restarting at every boundary reproduced every action and saved state. Only after replay do the archived contact grades enter the report.

| Policy | Returns | Offers reaching 1 / 2 / 3 / 4 / 8 | Measured rapid turns/s | Path after expiry, counts |
|---|---:|---:|---:|---:|
| Online | 30 | 9 / 9 / 7 / 3 / 0 | 12.08 | 8.02 |
| Broad frozen | 14 | 5 / 5 / 3 / 1 / 0 | 9.92 | 5.10 |
| Fixed quick | 33 | 10 / 10 / 8 / 3 / 0 | 12.54 | 8.36 |

Count consecutive returns from contact two with upward face speed above 50 mm/s and at least 45 mm rise. Online gained four openings and displaced none against broad, lost one against quick and cost more movement than broad. This is reused development evidence. The [synthetic observer examples](review.json) show motion on 27/116 retained intervals. They cannot validate a physical player.

[Protocol](PROTOCOL.md) · [Results](demo.json) · [Checks](checks.json) · [Source](../../scripts/continual/ready_kit_cli.py) · [Hashes](files.sha256)

For developers in the research checkout, run the following. The builder compares all 2,160 scalar decisions and all 288 archived carry choices. It verifies a byte-identical rebuild. With `--record` it creates only missing outputs. Final generation and 34 tests took 10.85 CPU seconds on CPU 3 including subprocesses, excluding development. Isolated Python 3.12 and 3.13 on Linux reproduced the demo and review reports. Windows and physical logs remain untested.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m scripts.continual.ready_kit_build
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_ready_kit_offline.py
sha256sum -c artifacts/cl1972_ready_kit/files.sha256
```
