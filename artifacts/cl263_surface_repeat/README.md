# CL263 · Gains against reset repeat, then regular skill degrades

[Protocol](PROTOCOL.md) · [Live sequence](../../scripts/continual/surface_repeat.py) · [Paired interventions](../../scripts/continual/surface_replay.py) · [Scorer](../../scripts/continual/surface_repeat_score.py) · [Results](results.json)

Apply the unchanged [CL262](../cl262_surface_memory/README.md) rule to 12 additional launches from CL255 without prior exposure to the altered condition. Repeat the same launches under regular physics with the same memory. Render both external camera streams from launch, verify the first earned cue and carry only actual optical measurements across decisions. These are conditional first replies after historical openings. Compare controls on the same public prefixes. Only online was executed as the factual player. Every actual award and contact and all unchanged regular awards matched the native replay.

| Muted movement | Legal / 12 | Stable | First five | Online saved / lost |
|---|---:|---:|---:|---:|
| Online | 5 | 2 | 1 | — |
| Clear every launch | 1 | 0 | 1 | 5 / 1 |
| Always drive | 4 | 2 | 1 | 3 / 2 |
| Learn forecast only | 2 | 1 | 1 | 4 / 1 |
| Rate only | 4 | 3 | 1 | 1 / 0 |
| Last measurement | 4 | 3 | 1 | 2 / 1 |
| Average residual | 4 | 2 | 2 | 3 / 2 |
| Fixed informed | 6 | 3 | 2 | 1 / 2 |
| Wins only | 2 | 1 | 0 | 3 / 0 |
| Faults only | 5 | 4 | 1 | 0 / 0 |
| Vertical only | 5 | 4 | 3 | 3 / 3 |
| Full with vertical selection held | 7 | 4 | 3 | 0 / 2 |

The learner beat reset by four but beat unconditional drive by only one. The rule required two more than each. The fixed informed estimate exceeded online. Retaining only measurements from faults produced the same legal awards. The secondary fixed-selection comparison gained two against vertical only.

| Restored regular | Legal / 12 | Stable | First five | Stronger movements |
|---|---:|---:|---:|---:|
| Carry through transition | 3 | 3 | 1 | 12 |
| Freeze at switch | 3 | 3 | 1 | 12 |
| Restart adaptation at switch | 6 | 5 | 3 | 0 |
| Unchanged practiced player | 8 | 6 | 3 | 0 |

**Both thresholds failed.** Continuing to average the two dynamics left the stronger stroke active for all 12 regular shots and cost five previous wins. [CL264](../cl264_surface_switch/README.md) tests recognition without switch labels.

Run python -m scripts.continual.surface_repeat, python -m scripts.continual.surface_replay and python -m scripts.continual.surface_repeat_score under CL161 settings. 507 matched branches and 92.28 CPU seconds including actual execution.
