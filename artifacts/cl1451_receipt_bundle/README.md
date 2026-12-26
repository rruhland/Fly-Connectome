# Ready v3 pitch replay · CL1451

Review recorded arm movements offline. The reader computes relative pitch proposals and learns from the recorded commands and encoder readings. It has no connection to a robot, no independent release or stop decision, and no absolute hardware limits. Do not send these proposals to an arm.

## Try the two simulated drops

Extract `receipt-bundle.zip`, open a terminal in the extracted `receipt-bundle` folder and use Python 3.10 or newer with NumPy installed. The package runs locally without a repository, network access or a device. Use the same Python executable for every command.

```sh
python replay.py example
```

Expect two learned movements with 23 proposals each. The two simulated records are examples of the input format. The count says nothing about successful hits. Add `--json` for detailed output.

## Save and resume

For your own data, put non-demo Ready v3 JSON records from a single arm and uninterrupted clock session into folders named `first` and `later`. The reader processes every `*.json` file in filename order. Use names that sort in time order. Keep histories and reports outside these folders.

To try this with the examples, copy `example/drop-0.json` into `first` and `example/drop-1.json` into `later`. Then run the two commands in order.

```sh
python replay.py first --save history.json
python replay.py later --resume history.json --save continued.json
```

The second command should report two accepted active records and two distinct movements for the examples. A saved history contains the learned arm profile, last active end time and record identities. Use a fresh output filename each time. The reader refuses to overwrite a history and writes only after the whole folder validates. Start a new history if the clock restarts. Use histories created by this reader.

Running `python replay.py later --resume continued.json` should reject the duplicate. An identical movement with different optical evidence can be accepted as a separate record, marked `repeated movement`, without learning that movement again. Identical evidence from genuinely separate attempts is indistinguishable. Inactive records add no lesson.

## Verification

CL1451 packages the unchanged CL1450 reader, its Python dependencies, four parameter files and the two CL1300 examples. An extracted copy was compared with the repository command on the same interpreter, with no PYTHONPATH. The checks cover full JSON output, saved state, separate processes for the two drops, duplicate rejection and overwrite protection.
