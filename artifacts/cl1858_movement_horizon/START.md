# Review an existing movement record offline

[Download the reader](travel-reader.pyz) · [Evidence and limitations](README.md) · [Source](../../scripts/continual/movement_horizon_reader.py)

Use an existing numeric command and encoder record only. The reader has no hardware, camera, network or motor interface. It cannot authorize motion, diagnose a stop, estimate collision risk or establish paddle stillness. Significant motion can continue after an unchanged encoder read. All estimates are experimental. The included weights come from simulated table movement practice. No Desk readings are bundled.

## Try the synthetic example

Use Python 3.10 or newer with NumPy already available. In the folder containing the download, run these commands with new output filenames.

```sh
python travel-reader.pyz --example > example.json
python travel-reader.pyz --input example.json > estimates.json
```

## Prepare an existing record

The example gives the complete JSON structure. Keep a single chronological list of movements from the same installation. Memory carries across entries. Run a fresh invocation for an independent history.

Each movement has an optional `id`, an `increments` list of N issued command changes and an `encoders` list of N+1 measured positions. Every row contains three integer encoder counts in shoulder, elbow and wrist pitch order. Use the hardware's existing calibrated sign for both command and measurement. Include unchanged writes as zero increments at their actual read intervals. Never fill missing samples with zeros.

Encoder row 0 is the observation just before the first write. Increment 0 is that write minus the preceding issued position. Encoder row 1 is the first receipt after that write and before the next write. Continue in that order. Use only complete, time-aligned records of separate movements starting from rest. The reader assumes comparable sampling intervals and does not rescale time.

## Read the output

Each `forecasts` entry is calculated before seeing the next receipt. Keys `1`, `3` and `8` are horizons in reads starting with the response to the current write. Each list follows `roles` order. All values estimate the greatest cumulative absolute movement among the three axes, in counts, if the issued target stays unchanged throughout the horizon. A later command change invalidates that assumption. Estimates can extend beyond the saved record. Do not treat missing future observations as evidence that a prediction was correct.

`carry` is the learned estimate. `reset` forgets prior movements. `fixed` uses the broad practice mean and `nominal` uses the nominal practice response. `last_speed` and `zero` are comparison values. The 16 eligible historical Desk records gave a small advantage to memory at three reads. At one read the fixed mean did better. The full half-second comparison in the report was simulation only.
