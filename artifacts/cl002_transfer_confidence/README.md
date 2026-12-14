# CL002 · Faster wrist adaptation damages the prior table model

[Protocol](PROTOCOL.md) · [Results by release](results.json) · [Evaluation](../../scripts/continual/transfer_confidence.py)

On eight separate [TT2342](../tt2342_depth_slide/protocol.json) simulated wrist-only trajectories, carry the five learned joint response equations from CL001. At the start of each release, reduce the strength of past evidence while retaining the table coefficients. Update from the next observed reading after each active command. Each model sees identical stored actions. After 60 updates test the changed equations on the same 19 rapid table contrasts without any intervening table practice or restoration.

| Encoder MAE, milliradians | Table prior with reduced certainty | Full prior updated | Frozen | Cold with reduced certainty | Original cold |
|---|---:|---:|---:|---:|---:|
| First active movement | 0.519 | 0.519 | 0.519 | 3.038 | 3.038 |
| First five | 1.957 | 1.954 | 1.954 | 1.910 | 1.704 |
| Movements 6–60 | 1.646 | 1.891 | 1.892 | 1.673 | 1.892 |
| All 60 | 1.672 | 1.896 | 1.897 | 1.693 | 1.876 |
| Rapid table contrasts after 60 | 28.829 | 11.988 | 11.979 | 28.878 | 30.254 |

**Reject a single global update at the switch.** Reducing certainty improved later predictions 13.0% over frozen and 12.9% over the fully weighted estimate. The advantage over equally adaptive cold was only 1.6%. All three later advantages survived removing the most favorable release. The first five lost to cold. More seriously, mean table contrast error increased **141%** when the adapted equations were carried back. With all encoders rounded to 4,096 counts per turn, later wrist error still improved 12.8% vs frozen and table error increased 141%. Rounding tests one sensor limitation in simulation.

The wrist metric measures one-step increment errors. Table probes measure a different quantity, the differential response to alternative three-command sequences. These fixed recordings combine changes in movement size, arm pose, mounting and dynamics. The experiment cannot determine which change caused interference. It did not change motor commands, count new returns, or demonstrate physical transfer.

Next isolate the movement and body changes with matched commands before choosing a representation. Test whether a response conditional on sensor history can preserve table accuracy while adapting to different command sizes. Compare to an explicit task switch as a diagnostic. Do not tune precision on these releases.

```sh
OPENBLAS_NUM_THREADS=1 python -m scripts.continual.transfer_confidence
python -m pytest -q tests/test_continual_response.py
```
