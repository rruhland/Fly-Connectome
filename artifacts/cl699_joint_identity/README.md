# CL699 · The real inverse adapted, but table initialization did not win

[Design](PROTOCOL.md) · [Analysis](../../scripts/continual/joint_identity.cjs) · [Trial evidence](results.json) · [CL698 simulation audit](../cl698_action_identity/README.md) · [Desk 65](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/README.md)

**There is a small, consistent update effect. Table initialization lost the main comparison.** On the first five measurable intervals of every R8 activation, updating the CL694 inverse reduced error vs freezing it. The mean gain was 0.0133°, or 0.0117° without the best activation. Starting this inverse cold and learning from the recorded trajectory beat the table-initialized online inverse on 7/8 activations, including the first. The active and small commands tell different stories.

| Method | R8 opening | R8 active | R8 small | R8 whole | R7 opening |
|---|---:|---:|---:|---:|---:|
| CL694 online | 0.3106 | 0.3684 | 0.0754 | 0.1613 | 0.2857 |
| Frozen | 0.3239 | 0.3905 | 0.0520 | 0.1709 | 0.2880 |
| Reset to table each time | 0.3230 | 0.3889 | 0.0552 | 0.1691 | 0.2873 |
| Cold online | 0.2769 | 0.3148 | 0.1484 | 0.1465 | 0.2980 |
| Zero new labels | 0.3334 | 0.4056 | 0.0390 | 0.1769 | 0.2993 |
| Rotate pitch labels | 0.3115 | 0.3704 | 0.0726 | 0.1623 | 0.2876 |
| Previous exchange labels | 0.3162 | 0.3672 | 0.1158 | 0.1566 | 0.3041 |
| One common prediction | 0.3037 | 0.3621 | 0.0645 | 0.1613 | 0.2732 |
| Common plus separate deviations | 0.3079 | 0.3651 | 0.0754 | 0.1611 | 0.2845 |
| Predict zero | 0.3668 | 0.4512 | 0.0161 | 0.1862 | 0.3058 |
| Repeat previous command | 0.4076 | 0.4611 | 0.2388 | 0.1816 | 0.4403 |

Values are mean absolute errors in degrees, averaged within activation then across represented activations. R8 opening has 120 axis observations. Active is above 0.13° (97 components in eight activations), small is the remaining 23 in seven. Whole includes 543 components. R7 opening has 150 observations across ten separate activations. R7 starts independently with the same table initialization. The public split corresponds to controller builds, with different policies, camera schedules and mixed histories. The records are dependent.

## What transferred?

* **Update vs prior.** CL694 online beat frozen and resetting each time, and narrowly beat rotated labels on all eight R8 openings. Replacing CL694 with CL692, shifting the assumed initial tracking offset by ±0.25° or restarting with R7 preserved the mean ordering vs frozen and rotated. On R7, online won only five and lost five against frozen. In the whole R8 record, labels delayed one exchange beat online.
* **Joint identity.** Rotating the three training labels preserved their common component. It cost just 0.00089° on the R8 opening. This difference is much smaller than a single 0.01° reporting increment. The runs give little resolution for separating the joints. A predictor assigning one common action to all three axes scored better than the pooled online fit on both openings. Predicting no difference between joints can do well when the controller usually lifts them together.
* **New split.** Fit one copy of the prior to the three-axis mean, weighted by three, and another to within-exchange deviations. The design conserves the summed new sufficient statistics. It lowered differential error from 0.0812° to 0.0760° on R8 and 0.1003° to 0.0980° on R7. Both improvements missed the 10% screen. Stop this split. No controller change.
* **Table contribution.** CL694 online scored 0.3495° on activation 51 vs cold 0.3181°. Cold benefited on large changes but had about twice the online error on the small ones. Prior work in [Desk 21](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk21/README.md) showed that a cold inverse can reconstruct another controller's actions while failing to initiate its own lift. Keep the table response as a behavioral baseline.

## Limits and next test

We reconstructed a requested **increment** from the measured endpoints spanning three exchanges. Predictions were scored before updating on that example. The endpoint includes the consequences of later commands. This is neither a forecast nor evidence that any learner could choose a good stroke from a live image. The controller that generated these logs had already learned across many earlier attempts. Resetting an offline regression cannot rewind that experience or create a new zero-shot release.

Use the [acknowledged-action coordinates](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_issued.py) only for the three published pitch axes, with no intervening synthetic reads. Initial encoder and target had separate zero points. Absolute offsets, pan, roll, filtering and private history are unavailable. We evaluated all complete reported rows as entered and tested only a common offset. Known desk failures are development data.

Stop ranking inverse variants on this archive. Test the **same initial table controller** with a separately learned correction for delayed execution, using the commands that actually reached the simulated bus. Preserve the desired reference. Compare to the original internal update, freezing, zero new labels, and broken association. Score actual second and third strikes, misses, reset and active table retention, including distinct drives and nonuniform joint demands. The CL696 fit alone is too uncertain for ranking such policies.

```sh
git fetch origin real-bouncing
node scripts/continual/joint_identity.cjs | diff - artifacts/cl699_joint_identity/results.json
```

The full V8 run rebuilt both priors from the public table archives and reproduced the cached-prior results exactly. Checks cover history size, matched feature matrices, first-activation reset equality and conservation of the split statistics. Node file I/O and native physics await a working cloud machine. No device access, live code, raw images or private checkpoints.
