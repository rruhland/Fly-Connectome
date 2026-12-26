# CL1529 · Both encoder histories show the lost drive on a shared clock

[Protocol](PROTOCOL.md) · [Recovery](../../scripts/continual/filtered_drive_delivery_replay.py) · [Tapes](tapes.json.gz) · [Analysis](../../scripts/continual/filtered_drive_delivery.py) · [Results](results.json) · [Tests and joint comparison](../../tests/test_filtered_drive_delivery.py)

**All 12 nominal strokes lost drive at the public forecast time.** The [CL1525](../cl1525_filtered_drive/README.md) prediction was a median gain of .061 m/s. Measured encoders give a median change of −.103 m/s using the identical forecast, point, learned rotary geometry and one-read difference. The [CL1516](../cl1516_drive_margin/README.md) estimates at separate public encounter times gave −.074 m/s. All 12 also lost drive on the last whole read at or before the common deadline. Zero of 12 met the positive test, short of seven.

| Offset in reads | −1 | −½ | 0 | +½ | +1 |
|---|---:|---:|---:|---:|---:|
| Predicted drive increases | 12 | 12 | 12 | 12 | 12 |
| Measured drive increases | 0 | 0 | 0 | 0 | 1 |
| Median change m/s | −.098 | −.105 | −.103 | −.088 | −.062 |
| Median loft change ° | 1.02 | 1.16 | 1.29 | 1.41 | 1.48 |

Split the change of center speed along the face normal exactly into the mean normal dotted with the velocity change and the mean velocity dotted with the normal change. The remaining term comes from rotation at the forecast point. At center these contributions have medians −.117, +.011 and +.007 m/s respectively. The translation term was negative at every offset on every cue. Loft increased throughout. This isolates the discrepancy within public motion tracking. A forecast point need not coincide with physical contact.

## Recovery and timing

The original [CL1507](../cl1507_response_transfer/README.md) histories match CL1516's command and encoder fingerprints. Reissue CL1516's altered commands on the original development simulator, initially assuming the original recovery time. Seven altered strokes reproduced this way. Run the original active vision loop for the five exceptions. Accept only exact full command and encoder fingerprints. All 12 match. All pairs have identical motion estimates at and just before the first differing command. Encoders first change one read later on all 12.

An additional joint check compares the filter with the measured changes using each tape's own bounded commands. Signs agree on 59 of 60 joint changes one read after the edit. At the forecast instant the second joint contributes the largest absolute position error in reference-stride units on ten cues. Its median displacement change is −.257 strides against a prediction near zero. Its median preceding speed change is +.003 strides/read against +.081 predicted. Accurate initial direction does not validate motion over the next ten reads. Check multi-read tracking before further stroke corrections.

## Reproduction

Use Python modules `scripts.continual.filtered_drive_delivery_replay` then `scripts.continual.filtered_drive_delivery` in a clean output directory with the protocol and prior archives in place. Both create files exclusively. Use `pytest -q tests/test_filtered_drive_delivery.py` to verify saved results. Three tests passed. Recovery used 69.26 CPU seconds, analysis 1.35 and two test invocations 2.30, about 73 seconds plus a small exploratory read. The reruns exceeded the rough 60 s allocation. One CPU core, no new controller, no qualification.
