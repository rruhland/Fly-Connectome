# Carry a local model of joint motion

This offline reader predicts the next pitch encoder change from recent measurements and issued references. Nothing connects to a device. It cannot issue commands, validate a contact or decide when to move.

Use Python 3.10 or newer with NumPy installed. Extract the ZIP and open a terminal in the directory containing this file. Try the public example with the table-trained model first, then give it the earlier physical experience.

```sh
python -m motion.servo_profile later.csv
python -m motion.servo_profile later.csv --resume desk-early.json
```

The second example should finish at about .06946° mean absolute error. Both commands learn while replaying records in order. Neither writes anything. The example history comes from public SO-101 Desk 65 activations 41–50. The CSV contains 51–58.

## Reuse your own previous recordings

Point the reader at a directory containing just one session's original numeric Ready v3 drop JSON files in timestamp filename order. You can also use a readings.csv file in the Desk 65 format. Keep any saved profile outside the input directories.

```sh
python -m motion.servo_profile first-session --save my-arm.json
python -m motion.servo_profile second-session --resume my-arm.json --save updated-arm.json
```

Use a new output filename each time. Start a separate profile for a different body or control cadence. Profiles include motion examples and should stay local. The reader resets the immediate command history on each activation and keeps the learned coefficients, model scores and up to 512 completed movement examples across activations. It rejects exact duplicate movement histories. It expects continuous 20–50 ms exchange intervals, position feedback and acknowledged references. Discontinuous recordings cannot teach this reader. A smaller prediction error does not establish less vibration or better bouncing.
