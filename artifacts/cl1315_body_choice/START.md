# Recognize earlier arm behavior from joint feedback

Use Python 3.10 or newer with NumPy. Extract the ZIP, open the directory containing this file and try the included public SO-101 example.

```sh
python -m motion.body_choice later.csv --profile desk-early.json
```

Expect approximately .06976° mean absolute error predicting the next joint readings. The model starts with equal weight on the earlier Desk 65 recordings and a table-trained model with no experience on that setup. It updates both working copies after each reading. The printed weights describe which forecasts have been more accurate. They are not probabilities that a camera or arm is connected correctly.

## Keep experience from separate sessions

Use a folder of original numeric Ready v3 drop JSONs from one session in timestamp filename order, or a readings.csv file in the Desk 65 format. Keep saved profiles outside recording folders. For example, to keep two distinct sessions and reuse both on a third, run

```sh
python -m motion.body_choice first-session --save first.json
python -m motion.body_choice second-session --profile first.json --save second.json
python -m motion.body_choice third-session --profile first.json --profile second.json
```

Each invocation begins a new session. There is always a fresh table-trained candidate. The optional save file contains this candidate after local practice, so that it represents the new session without overwriting earlier skills. Earlier profiles remain intact. The saved file includes movement examples. Keep it local. Exact repeated activations, broken reference histories and cadence outside 20–50 ms cannot be used. Use the included single-profile reader instead if you want to keep adapting one known model across sessions.

The reader estimates shoulder, elbow and wrist pitch changes from issued references and joint measurements. It never accesses cameras, a robot or the network. It cannot estimate actual contact, ensure smooth movement, validate hardware or authorize a trial.
