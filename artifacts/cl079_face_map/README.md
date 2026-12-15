# CL079 · Learned blade pose raised legal returns but missed the replication rule

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/face_map.py) · [Trials](../../scripts/continual/face_trials.py) · [Scoring](../../scripts/continual/face_score.py) · [Results](results.json)

**The full correction kept every existing nominal win and added eight.** Five high returns survived both 1 mm shifts. All five came from CL064. None survived on CL048, despite five nominal wins there. Stop the single linear correction as specified. [CL082](../cl082_contact_band/README.md) examines where these gains disappear.

| On 18 higher inputs | Touch | Forward | Legal | Stable | Stable CL048 / CL064 |
|---|---:|---:|---:|---:|---:|
| TT2051 | 8 | 4 | 3 | 0 | 0 / 0 |
| Nearest practice stroke | 7 | 6 | 3 | 2 | 2 / 0 |
| Learned center and normal | 13 | 11 | 11 | 5 | 0 / 5 |
| Center only | 12 | 11 | 9 | 3 | 1 / 2 |
| Normal only | 7 | 6 | 5 | 1 | 1 / 0 |
| Both with forecast time alone | 12 | 9 | 4 | 1 | 0 / 1 |

On all 41 archived game arrivals the fixed TT2051 player got 18 legal and 15 stable vs 26 and 20 with the learned pose above 1.04 m and TT2051 elsewhere. Shallow rose from 5 legal and 3 stable to 12 and 6 on 27 inputs. Stable here means legal at nominal and both endpoints. The adjusted arm lost one previous contact on a failed shot and gained six contacts. Keeping the timing residual helped substantially here, despite the earlier result with teacher angles in CL078.

**Method.** The CL034 and CL035 practice teacher supplied early drives. After removing every launch shared with the 41 evaluation inputs, one central stable demonstration remained per successful arrival, 61 from 37 launches. Train a regularized linear map from the side-normalized TT1730 forecast, depth and time offset to blade center relative to the projected ball and to blade normal. Leave one launch out at a time within practice. Median center error fell from 64.3 to 47.0 mm and normal error from 6.19° to 5.56° relative to nearest. These compare to demonstrated poses, which need not be unique.

At query, use the nearest demonstration's depth, rates and timing residual. The optical model predicts the required center and normal there. A fixed local inverse computed in advance from TT1065 converts the difference to joint angles with one bounded multiplication. No search, future ball information or backpropagation. The known stand translation cancels in the relative center correction. All 41 original awards and perturbation checks reproduced. These are simulated counterfactuals on known game prefixes, with no live or online gains established. Cost 231 evaluations and 14.56 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional regeneration changes timing metadata
# .venv/bin/python -m scripts.continual.face_trials
.venv/bin/python -m scripts.continual.face_score
.venv/bin/python -m pytest -q tests/test_face_map.py
```
