# Credit a short arm movement for the rally that follows

This study asks whether two physically legal strokes from the same optical and encoder state can be distinguished by what their **issued joint commands** are likely to earn later. It does not change the desired outgoing aim, select a whole memory bank, or predict the action value from simulated ballistic outcomes.

The method adapts [Model-Free Episodic Control](https://arxiv.org/abs/1606.04460). Rather than recalling the maximum observed reward for an action, it remembers the **difference** in subsequent real return count from two actions taken at the same state. The shared receiving difficulty cancels in the difference. A small regularized kernel compares public stereo position and velocity, own encoders, last requested references and encoder-difference rates, together with two three-clock means of the direct signed joint action. No neural retraining is needed.

## Physical assay

The 29 development and 15 assessment forks are release-disjoint. At each fork the two runs of the same body have identical prior native events, RGB and own encoder readings and the incoming ball is physically identical. Both chosen strokes in the source archive legally landed. The feature window is fixed at six issued control clocks (100 ms) from the first changed command. Forks that touch before the end of that window are excluded before readout fitting. The later intervention is the **full actual stroke**, so a predictive result would not by itself isolate the causal effect of six commands alone. The six clocks ending at the final different pre-impact command are separately recorded as an analysis-only crop. Finding that clock requires looking at both completed stroke tapes, so it is not a deployable feature rule.

The paired replay reproduces a previously recorded common random TT55 request, the two actual candidate departures and their archived first next receiving suffixes. It then continues optically with the same frozen partner-reply receiver, with the usual broad reactive opponent. Matching request targets do not force identical realized far-side strikes. Each branch earns up to three further actual legal own returns. The chosen stroke and the opening do not count toward that utility. Development uses one preassigned common draw per fork, assessment two. The state-only control has the same value for both actions at a common query. The shuffled-label control swaps the contrast labels within development forks. None of the exact native diagnostic variables enter the learner. [Registered source, causal window and assignment](protocol.json)

The separate whole-point roster repairs one inherited carry overlap before any held outcome. It is disjoint from the value training, matched assay and releases underlying the older TT107 motor carry. In live use the score may only change the relative rank of already physically screened motions. The existing RGB-based legality and robustness guard is shared by both arms. The action memory itself only sees the six candidate motor writes, derived by the known actuator slew from the current command reference. [Conditional whole-point roster](whole.protocol.json)

## The outgoing stroke mattered, but the short-action readout did not generalize

Changing the legal stroke changed the next three return counts on **16 of 30** held common draws. Importantly, the counts still differed on **13 of 25** draws where both branches had already returned the very next ball. None of these forks was cut off by the time limit, though the outcome was intentionally capped at three additional returns. Stroke choice can change the later rally, not just whether the next ball is reachable. But which stroke was better was noisy. Only two of the five releases with a decisive contrast on both draws favored the same stroke twice. [Actual development continuations](train.json.gz) · [Blind physical continuations](held.json.gz)

| Held predictor | Correct direction on nine non-tied fork averages | Extra returns versus balanced choice |
|---|---:|---:|
| State only | Tied by design | 0 |
| State plus first 100 ms of issued actions | 4/9 | +0.050 |
| Same model under its proposed live confidence threshold | 0/9, with five calls overall | −0.083 |
| Retrospective final pre-impact action window | 3/9 | −0.083 |

The unthresholded gain was +0.050 further returns with a 95% release-bootstrap interval of −0.183 to +0.300. The within-fork label-shuffle test gave p=.351. Predicting the actual value of each arm also worsened, from mean squared error .492 for state alone to .501 with actions. The early 100 ms captured a median 63.7% of the total pre-impact command difference energy, but the later, noncausal window gave no improvement. Leave-one-release-out development looked better at 11/16 correct directions, so its apparent promise did not survive the independent test.

The action memory was not installed in ordinary games. The held results did not meet the registered promotion criterion, and the confidence filter actually picked the worse stroke on the forks where it made a decisive choice. [Paired scores, controls and uncertainty](prediction.json) · [Frozen fitted action memory](credit.npz)

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt112_motor_utility train
python -m scripts.experimental.tt112_motor_utility held
python -m scripts.experimental.tt112_motor_utility judge
python -m pytest -q tests/test_tt112_motor_utility.py
```
