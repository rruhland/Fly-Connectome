# Wrist-only deployment after table calibration

**The online player reached the 4.5-second cutoff on all four new wrist-only releases.** Two frozen runs ended early. On two separate longer releases the online player reached **44 verified consecutive flights** each before the 15-second cutoff. A control retaining only the latest correction also lasted the full time.

The wrist camera alone supplied RGB during these trials. The player also received encoder readings and current references. It inherited TT1290 table history, TT1711 two-camera table calibration, known ball diameter, the supplied bounce mode, ready pose and 120 mm target. The experiment uses the corrected attachment in simulation. Neither the setting nor the release ID enters the controller. The TT1840 tilt correction starts at zero each time. There are no previous bounce trials in the player state. The controller design has been informed by earlier simulation experiments.

| Setting and camera | Frozen TT1750 | Online TT1840 | First rise, both |
|---|---:|---:|---:|
| D wrist | 6 then rim | 13 capped | 129.7 mm |
| C wrist | 13 capped | 13 capped | 112.8 mm |
| E wrist | 13 capped | 13 capped | 125.3 mm |
| F wrist | 4 then rim | 12 capped | 159.5 mm |
| E wrist and external | 13 capped | 13 capped | 150.8 mm |
| F wrist and external | 2 then drop | 12 capped | 200.2 mm |

E and F introduced new combinations of ball mass, stiffness, damping, friction, drive gain, force limit, armature, polling, play, response time and gusts. The paired two-camera repeats reuse the E and F releases. One release per profile gives little evidence about the full distribution of outcomes. The first apex was unchanged by adaptation in each pair. Every online run had a track estimate on every control after acquisition. In the frozen runs C wrist lacked three subsequent estimates and F with both cameras lacked eight. Estimates can include forecasts.

## How much does previous flight history help?

[TT1832](../tt1832_wrist_memory/protocol.json) enrolled two new drops on the profiles with earlier frozen failures. The latest-flight controller applies the same error gain and bound but forgets the previous tilt at each new correction. The full version retains 90%. Both survived all 900 controls in all three pairs. Mean absolute depth errors use impact centers on consecutive credited contacts 3 to 43, relative to the usable target on the face.

| Setting and camera | Latest only, flights | Carry, flights | Latest error | Carry error |
|---|---:|---:|---:|---:|
| D wrist | 43 | 44 | 35.98 mm | 10.33 mm |
| F wrist | 43 | 44 | 37.32 mm | 10.08 mm |
| F wrist and external | 43 | 44 | 40.94 mm | 12.00 mm |

Memory improved depth control on these releases. Flight frequency affects capped counts. There was no demonstrated extension of survival over the latest-only control. The tilt adjustment is transient within each release. These trials establish neither table-to-bounce superiority over a cold robot nor physical hardware transfer.

[Short plan](protocol.json) · [Runner](../../scripts/experimental/tt1830_wrist_drift.py) · [Public command audit](../../scripts/experimental/tt1831_wrist_audit.py) · [Short results](../tt1831_wrist_audit/summary.json) · [Long runner](../../scripts/experimental/tt1832_wrist_memory.py) · [Long results](../tt1832_wrist_memory/summary.json) · [Tests](../../tests/test_tt1830_wrist_drift.py) · [Two-camera experiment](../tt1840_optical_drift/README.md)

The runners skip saved records with matching plan hashes. The audits reconstruct each command from recorded public packets, check state and the first difference, match drive and force hashes against native reissue receipts and count uninterrupted credits. From the repository root, use the saved protocols.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
for i in 0 1 2 3
do
    .venv/bin/python -m scripts.experimental.tt1830_wrist_drift run "$i" "$i"
done
.venv/bin/python -m scripts.experimental.tt1831_wrist_audit
for i in 0 1
do
    .venv/bin/python -m scripts.experimental.tt1832_wrist_memory run "$i" "$i"
done
.venv/bin/python -m scripts.experimental.tt1832_wrist_memory audit
```
