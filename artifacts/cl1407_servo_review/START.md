# Review SO-101 movement from saved attempts

This is offline only. It cannot see a camera or connect to the arm. It cannot tell you that a paddle is secure, a drop is safe or the arm has stopped moving.

Extract the archive. With Python 3.10 or newer and NumPy installed, run these commands in the extracted directory.

```sh
python review.py later.csv --resume earlier.json
python review.py example
```

The first example resumes from ten public Desk 65 recordings and checks eight later ones. Look for two of six abrupt reversals flagged and three misses on unchanged targets. The second example uses two simulated drops with synthetic limits. These examples describe different setups. Start a new profile with your own recordings.

## Learn from a recorded session

Pass a folder containing only timestamp-ordered numeric Ready v3 drop JSON files from one clock session. The reader also accepts a Desk 65 format readings.csv. If the folder contains both, the CSV takes precedence. CSV files lack joint limits. Keep profile files outside the session folders.

```sh
python review.py my-first-session --save arm-1.json
python review.py my-next-session --resume arm-1.json --save arm-2.json
```

Use separate profiles for different arms, joint conventions, payloads and sampling rates. The reader refuses to overwrite a file and rejects exact duplicate motion histories. Saved profiles contain local movement examples and fingerprints. Keep them private. Only use profiles made by this reader. For a machine-readable report add `--json`.

## Interpret the measurements

- Each forecast uses the last known motion and the target actually issued. The next encoder reading tests it before the learner updates. The first interval of a fresh profile lacks an error history and receives no interval score. Supported intervals are 20–50 ms.
- Mean error is the average absolute prediction error across shoulder, elbow and wrist pitch. Coverage measures how often those joint changes fell inside the estimated 90% interval with a half-count allowance for quantization. It describes these readings only. It has no guaranteed future coverage.
- An abrupt reversal means two successive readings changed by at least two encoder counts in opposite directions after rounding. A hold means that all three pitch targets were unchanged in the preceding exchange. A flag needs an estimated probability of at least half. A low probability can still miss a reversal. The list shows every observed reversal, including misses.
- Large steps exceed the simulation's eight-count pitch increment. Far targets exceed 34 counts from activation. Both allow .01° for rounded logs. The limits check uses the recorded joint bounds and the Ready ±8° local radius around the saved attempt home. A limited axis has less than 34 counts available in at least one direction at activation. The home may already include trim. Unknown limits stay unknown. These comparisons describe differences from simulation and never change settings.
