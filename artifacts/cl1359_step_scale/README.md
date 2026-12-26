# CL1359 · Does step size explain the mismatch on the real arm?

[Protocol](PROTOCOL.md) · [Fit and replay](../../scripts/continual/step_scale.py) · [Data](results.json)

Fit from Desk 65 activations 41–50, then predict each of 51–58 using the prior commands alone. The online variants learn once the entire current movement has been scored. All eight are reused development recordings. Use the [elbow study](../cl1271_response_shape/README.md) grid. Preserve the old terminal gain. Fit the preceding eight response knots to both position and change from the prior read. The split model adds another eight transient terms for the part of a write exceeding eight encoder counts. This threshold comes from simulated player authority.

Mean absolute error of signed joint change in degrees, averaged within each recording then across recordings with eligible intervals. Small and large classify the most recent change in the command for that axis. Turn is the first change opposite the last nonzero direction. Held is an unchanged request on that axis. Travel uses all three axes and a local linear height projection.

| Model | All | Held | Turn | Small | First five | Travel mm |
|---|---:|---:|---:|---:|---:|---:|
| Original | .0975 | .0776 | .1192 | .1219 | .1152 | .873 |
| Elbow | .0919 | .0783 | .1103 | .1113 | .0962 | .824 |
| Linear | .0899 | .0809 | .1118 | .1064 | .0897 | .759 |
| Split | .0937 | .0799 | .1163 | .1128 | .0901 | .805 |
| Online linear | .0891 | .0801 | .1110 | .1052 | .0866 | .760 |
| Online split | .0914 | .0791 | .1133 | .1089 | .0857 | .784 |

Of 591 axis intervals, 258 were held and 71 were turns. Just 19 followed a large write. The earliest command changes often precede little measured movement. Accuracy there gives limited information about later travel. Excluding 56, online linear still lost to the elbow model on held increments (.0804 vs .0791) and reversals (.1100 vs .1095). Keep the existing simulation. The distinction between a large and small request does not account for these errors.

Run `python -m scripts.continual.step_scale` with the pinned real-bouncing commit in the local Git history. CPU .09 s.
