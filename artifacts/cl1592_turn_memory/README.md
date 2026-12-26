# CL1592 · Learning the transient after a command changes direction

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/turn_memory.py) · [Results](results.json.gz) · [Tests](../../tests/test_turn_memory.py)

**Mean prediction errors fell by about 1%. None of the three real abrupt reversals on held commands was anticipated.** The model missed five of the six abrupt reversals overall and worsened shoulder error. Keep the stronger existing predictor and rule out this signal for deciding that the arm has stopped.

After two or more consecutive command changes in the same direction, emit a signed event if that joint stops or reverses. Learn a twelve-read impulse response per input and output axis jointly with the usual table-initialized eight-tap model of joint increments. No stored settling waveform. At each read the last measurement updates the previous prediction. Use the new command to predict the next observed change. Each new movement clears recent signals while preserving coefficients and covariance. Reversal scoring requires at least two counts of previous motion and an immediate step of at least two counts in the opposite direction.

Score public Desk 65 recordings 51–58 after 41–50. In simulation use four mixed histories from [CL1587](../cl1587_position_play/README.md) per player, starting evaluation after the first offer in each installation. Preserve an empty first offer when activation was missed. Use all observations from activation, including later settling, and exclude inactive intervals. Keep each history separate. Simulation uses a disturbance derived from 56, so there is no simulator-to-Desk training here.

| Mean absolute error of next encoder change in degrees | Ordinary updating | New updating | Reset each movement | Frozen after prior history | Subtract learned transient |
|---|---:|---:|---:|---:|---:|
| Desk, 197 intervals | .08688 | .08614 | .10472 | .08695 | .09012 |
| Rate control, 923 intervals | .03542 | .03513 | .04871 | .04097 | .03817 |
| Position control, 923 intervals | .03301 | .03270 | .04556 | .03761 | .03545 |

On the first scored movement the ordinary and new values were .08464 → .08469° Desk, .04081 → .04042° rate and .03755 → .03723° position. Desk shoulder error increased .09260 → .09329°. On the same 591 scalar observations [CL1406](../cl1406_servo_distribution/README.md) got .06863° with two correct and zero false calls. Its local model also missed all three on holds. The new model gave one correct and zero false calls on Desk. In simulation it caught 19 of 31 with two false calls for the rate player and 15 of 26 with one false call for position. The extra response term did not solve the recorded shoulder problem. No hardware or control use.

Run `python -m scripts.continual.turn_memory` with the public Desk Git object present and output absent. CPU 3.18 seconds.
