# Replay your SO-101 Ready sessions

This folder runs offline. It cannot see or move an arm. You need Python 3.10 or newer and NumPy. Open a terminal in this extracted directory.

## Try two simulated drops

Run the first drop and keep what the learner inferred about the arm. Then start a second process with that memory.

```sh
python replay.py first --save example-arm.json
python replay.py second --resume example-arm.json
```

Use a new name each time you save. The summary should report one learned movement, then two. The example files come from a simulated SO-101. Keep the example profile separate from your own arm.

## Review a recording

Point the reader at a folder containing only numeric Ready v3 drop JSON files from a single clock session, in timestamp filename order. Use the original marks, resting blade survey, wrist availability stamps in `onset.wrist` and joint exchanges. Active pitch readings should be 20–50 ms apart. Files with no activation supply no motion lesson. Keep the profiles outside the recording folders.

```sh
python replay.py my-first-session --save my-arm.json
python replay.py my-next-session --resume my-arm.json --save my-arm-updated.json
```

Start fresh when changing arms or sampling rates. Use a separate profile for a changed payload until the response is understood. Only the fitted pitch response, uncertainty and fingerprints of the previous movements persist. The reader rejects duplicate movement histories. Keep these files local.

## Read the output

Each proposal predicts a change in the shoulder, elbow and wrist pitch references. The next read follows what the arm actually received. The reader assumes a 40 ms side camera delay, centers pitch at activation and uses the simulated practice motor. Use `--json` to see per-exchange increments in encoder counts. The fraction matching the original commands can be low for a different controller or when separate limits changed a command. A recording cannot show how the real ball would have responded to these proposed movements.

The proposals exclude absolute joint and setup limits. Never send them to a motor. This tool cannot decide when to start, release the ball or stop. It cannot certify readiness or a successful bounce.
