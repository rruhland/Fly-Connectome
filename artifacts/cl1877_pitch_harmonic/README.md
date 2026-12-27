# CL1877 · Late pitch motion and the last write

**Keep the current player.** Correcting the shared pitch motion preserved every nominal strike at the chosen setting, but increased rapid turns and reduced timing margins. A separate response to a flight overdue without a recent visible rise reduced movement after expiry. In replication it changed just two final writes. Neither approach passed the motion checks on both panels.

![Mean pitch travel and individual changes during a 500 ms hold](travel.png)

## Comparison

[CL1874](../cl1874_return_phase/README.md) found that most extra jerk in joined play came from shoulder, elbow and wrist moving together after the first cycle. We reissued the joined drive on all 96 CL1869 drops and separately on the 24 CL1872 drops. The [shared starting states](../cl1880_rim_authority/PROTOCOL.md) use the verified CL1871 development cache and CL1872 reconstruction. These are earlier simulated histories with prior bounce practice. Baseline behavior on both panels was known. The [replication lock](REPLICATION.md) fixed all settings before applying any of the new interventions to that panel.

The pitch observer continued to learn from each arm's own rounded encoders. The mechanics, contacts and responses changed with the issued pitch commands. The joined player's cameras, other axes, independent brake logic and expiry stayed fixed. Thus an altered trajectory could receive images inconsistent with its new position. We used no contact information, actuator truth or evaluation labels for online action. No hardware, sealed launches, new camera play or safety changes.

A power requires consecutive contacts after the initial passive contact, before expiry, with paddle speed above 50 mm/s and rise at least 45 mm. Active hits count powered returns within an uninterrupted series of qualifying rises, allowing an intervening soft hit as in [CL1875](../cl1875_flight_support/README.md). Timing floors sum each offer's lowest power count across 13 arrival offsets from −10 to +10 ms with commands fixed.

| Panel and response | Powers | Through 2 / 3 / 4 / 8 | Floors 45 / 50 mm | Active hits | Drops with changed writes |
|---|---:|---:|---:|---:|---:|
| Development joined | 162 | 40 / 20 / 9 / 0 | 144 / 141 | 166 | — |
| Harmonic correction | 162 | 40 / 20 / 9 / 0 | 143 / 140 | 166 | 25 |
| Overdue response | 162 | 40 / 20 / 9 / 0 | 144 / 141 | 166 | 22 |
| Further decay | 162 | 40 / 20 / 9 / 0 | 144 / 141 | 166 | 22 |
| Replication joined | 41 | 13 / 4 / 2 / 0 | 39 / 39 | 49 | — |
| Harmonic correction | 41 | 13 / 4 / 2 / 0 | 39 / 39 | 49 | 8 |
| Overdue response | 41 | 13 / 4 / 2 / 0 | 39 / 39 | 49 | 2 |
| Further decay | 41 | 13 / 4 / 2 / 0 | 39 / 39 | 49 | 2 |

The selected responses tied every individual nominal score, including all opening failures. Openings were 86 and 20, rises 177 and 52, and powers under the 50 mm rise requirement 157 and 41. All changes were confined to 47 and 14 cyclic entries. Measurement below is on those switched drops. Speed is in degrees per second, jerk divided by speed in inverse seconds squared. Each pair gives issued / measured values. We average the CL712 active RMS metrics by matched duration on all five axes from the pre-start read through the first stopped read or the end of the record. Rapid counts are reversals within three reads of another reversal on the same axis, ignoring speeds ≤3°/s.

| Panel and response | Speed | Jerk / speed | Rapid turns | Mean pitch travel in 500 ms after expiry |
|---|---:|---:|---:|---:|
| Development joined | 25.59 / 20.53 | 617.66 / 540.39 | 46 / 39 | 1.623° |
| Harmonic correction | 25.49 / 20.51 | 617.65 / 540.47 | 47 / 44 | 1.622° |
| Overdue response | 25.49 / 20.49 | 611.85 / 540.26 | 48 / 39 | 1.492° |
| Further decay | 25.54 / 20.47 | 613.19 / 540.57 | 44 / 39 | 1.478° |
| Replication joined | 25.81 / 20.96 | 624.37 / 535.55 | 13 / 15 | 1.426° |
| Harmonic correction | 25.71 / 20.95 | 625.40 / 535.42 | 13 / 15 | 1.409° |
| Overdue or further decay | 25.80 / 20.96 | 623.69 / 535.55 | 13 / 15 | 1.409° |

### Why the harmonic correction failed

The [primary protocol](PROTOCOL.md) waits until 1.125 turns on the public cycle estimate. For a sinusoidal issued velocity with period P, the second difference in velocity equals −2(1 − cos(2π/P)) times the previous velocity. Discounting this curvature in the [shared correction](../../scripts/continual/pitch_harmonic.py) was meant to avoid fighting the useful motion. The selected gain was 1/8 with full discount. It changed 317 development writes before expiry, yet measured jerk per speed rose slightly. All 18 candidate settings increased measured rapid turns there. Independent correction at the same gain preserved 162 powers but gave 165 active hits and 42 measured rapid turns. Removing the discount reduced measured jerk per speed to 532.24 while displacing six powers, gaining one and losing two runs through four.

Even taking the highest score on every offer across this entire grid including joined would give only 169 and 47 powers. A second diagnostic restricted the choices on each drop to preserve powers, floors and active hits, both movement speeds within 5%, no increases in normalized jerk or rapid turns and no added post-expiry travel. With full outcome knowledge, measured jerk per speed could improve on 37/47 and 13/14 entries to pooled duration-weighted means 529.89 and 522.50. This is an unattainable per-drop choice. The fixed settings showed no comparable result.

### How late is too late?

The [exploratory response](OVERDUE.md) uses the absence of an upward side-camera slope above 0.25 m/s over the last three reads. Missing observations also supply no confirmation, so this signal is fallible. Once the public request is more than 3.5 reads overdue, blend the bounded rate toward half of the previous increment, reaching a 75% blend one read later. Reassess on every read. This kept all independent limits and stops.

Removing the ascent check cost nine development powers and recovered three. Three previous fourths were displaced. On replication, removing it actually gained one power on 187208 but increased rapid turns from 13 / 15 to 17 / 19. Reversing the cue cost six development powers without gains. Acting one read earlier lowered mean post-expiry pitch travel to 1.242° and 1.029°, with development measured rapid turns rising to 49, a lost power on 182005 and a gain on 186320. Each floor fell by one.

Four added rapid issued turns on two prolonged delays offset two removed elsewhere. The [single decay check](DECAY.md) reduced the remaining target contribution to one eighth over one additional read. Counting even tiny sign changes over the original active windows, development reversals fell from 1,442 to 1,425 issued and 1,324 to 1,319 measured. Total paths fell 1,384° → 1,360° and 1,150° → 1,141°. Normalized measured jerk increased. Replication never produced an additional changed write from this taper.

### What the arm did after expiry

The [independent Python check](../../scripts/continual/pitch_harmonic_horizon.py) matched 6,824 post-switch rate decisions across joined and the three selected variants. It reconstructed the simulated response and continued the final unchanged command for at least 15 more intervals on every actual expiry. It added no new score or permission to move. Travel sums the Euclidean joint displacement over the 15 intervals beginning at the first stopped observation. The chart reports pitch only, including 12 development and one replication tail requiring extension. Worst travel stayed at 3.174° and 2.258°.

Neither optical response changed a write before the last scored joined power. In development the overdue response altered 66 active writes on 22 drops. On 13 only the final write changed. Travel fell on 17 of the 38 expiries, rose on 182003 and 186319 and tied on the remaining 19. Replication changed the final write on 187207 and 187219. Excluding each panel's largest gain leaves mean reductions of 0.087° and 0.004°. Travel beyond the straight start-to-end distance fell from 0.603° to 0.571° and 0.455° to 0.439°.

With [post hoc windows](HORIZON.md) extending through the entire 500 ms hold, the 26 and nine complete five-axis records show a small reduction in measured jerk per speed, 536.13 → 533.85 and 513.22 → 513.01. Mean full-arm travel during the hold fell 1.653° → 1.585° and 1.474° → 1.454°. This small delayed response cannot establish stillness. The practical next question is whether the public encoder history can project pending travel before the last useful write while retaining rapid recovery when the next visible rise arrives. Keep the existing controller until both movement and retained play survive responsive camera variation.

## Records and reproduction

The [primary](development.json.gz), [overdue](overdue-development.json.gz) and [decay](decay-development.json.gz) records each contain the settings, source pins, per-offer rows, outcomes and motion totals. Corresponding [primary](replication.json.gz), [overdue](overdue-replication.json.gz) and [decay](decay-replication.json.gz) replication records use the frozen choices. Use the slot indices in `match`. Non-switches store one identical slot. `changes` in a slot counts different tape samples including the held target. [Horizon](horizon.json.gz) counts only changed pre-expiry writes and includes reconstructed tail positions. The [combined input hashes](pins.json) include each record’s sources and the plotting and reproduction scripts. The seven numerical records total 85.10 CPU seconds including compiler children and excluding output compression, tests, inspection, plotting and repeat verification. Eight tests passed.

Use the repository environment and prior pinned data. The [reproducer](../../scripts/continual/pitch_harmonic_reproduce.py) checks each recalculation against the original locked payload, ignoring only its CPU timer. It leaves all outputs intact.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1877_pitch_harmonic/files.sha256
taskset -c 1 .venv/bin/python -m pytest -q tests/test_pitch_harmonic.py
taskset -c 1 .venv/bin/python -m scripts.continual.pitch_harmonic_reproduce
```
