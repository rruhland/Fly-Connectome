# Predicting the effect of a wrist correction

In [TT1360](../tt1360_coupled_lift/README.md) the motor fell short of its intended vertical lift. This [intervention](../../scripts/experimental/tt1383_local_response.py) propagates local command effects forward through the fixed TT1380 fit with motor gains and limits. One damped linear solve converts the same desired paddle velocity and tilt change into direct drive changes at control eight. Learning uses ridge regression. No backpropagation, candidate search or referee state in the correction.

The positive correction stayed at **17/35** on development, **7/9** on retention and **0/11** on the left panel. Each of the first two sets traded a win for a loss. Among the 21 active development pairs, median extra upward velocity was only 0.001 m/s. Better prediction on earlier ordinary swings did not fix the response to altered movements. Stop this correction.

[Protocol](protocol.json) · [Results](summary.json)
