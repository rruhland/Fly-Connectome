# CL206 · Which command changes move the arm?

[Protocol](PROTOCOL.md) · [Evaluator](../../scripts/continual/motion_effect.py) · [Results](results.json)

Give CL203 one movement from each of 64 earlier inputs after excluding all CL176 launches. Start alternative continuations from the same two encoder and reference samples. Measure how their predicted differences compare with native movements. All comparisons below are historical interventions. Native impact time and state are grader observations only.

On 12 inputs, 430 single pulses changed a command. Of these, 169 had negligible physical effect over the final two samples, 251 exceeded .003 rad and 10 fell between thresholds. Ranking by predicted maximum difference gave **AUC .896** vs .736 after stock practice and .617 for capped pursuit. Within shoulder and wrist flexion, AUC was .890 and .976. Elbow had no negligible examples. The pulse measurements concern encoder separation at scheduled times and can include motion after a collision.

| Measured-instant mean error | Zero change | Capped | Stock | Varied |
|---|---:|---:|---:|---:|
| CL176 center, mm | 11.30 | 21.24 | 14.80 | 4.98 |
| CL205 center, mm | 16.37 | 20.29 | 14.04 | 15.70 |
| CL176 face normal | .00888 | .01562 | .00791 | .00406 |
| CL205 face normal | .03797 | .04493 | .02760 | .03101 |
| CL176 center velocity, m/s | .143 | .788 | .384 | .177 |
| CL205 center velocity, m/s | .127 | .193 | .223 | .176 |

CL176 includes 137 paired changes on 28 inputs with both strokes hitting. CL205 includes 87 on 36. Differences in direction use Euclidean distance of unit normal changes. Differences in velocity compare three-component vectors. Holding the sampling time at the original contact, every component also missed the gate. Stop this direct forecast for movement corrections. [CL207](../cl207_interval_limit/README.md) checks how accurately we can measure speed from control-rate samples.

Run `OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src .venv/bin/python -m scripts.continual.motion_effect`. CPU .37 seconds excluding imports.
