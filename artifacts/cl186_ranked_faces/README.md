# CL186 · Better ranking found legal examples without stable returns

[Plan](PROTOCOL.md) · [Offline teacher](../../scripts/continual/ranked_faces.py) · [Recount](../../scripts/continual/ranked_faces_score.py) · [Results](results.json)

Use the full [CL185](../cl185_loaded_travel/README.md) prediction as a cost when choosing contact posture and preparation time. Compare a simple speed limit and a static rank. Alternate the signs of pan when both have eligible candidates. The same budget of up to 12 movements applies to each rule. Only the teacher uses future flight. From CL178's 16 high misses without a legal action, withhold the two launches seen during CL185 practice. Separate the earlier known control from the other 13.

| Rule | Movements on 13 | Arrivals with contact | With legal return | Also legal at ±1 mm |
|---|---:|---:|---:|---:|
| Static | 128 | 1 | 0 | 0 |
| Capped follower | 128 | 4 | 1 | 0 |
| Learned arrival | 128 | 4 | 2 | 0 |

On the six additional arrivals the full predictor found nominal legal actions on 84 and 91. The simple follower found 91. On the separate control 17, the learned ranking found three nominal wins including its first choice, against zero for the other two rankings. None survived the endpoint checks. No reason to promote a new movement selector.

On the seven hard cases from CL184 the sampled pool contained **568 poses and only one sign of pan per arrival**. Zero met the .45 rad estimated arrival tolerance. Neither ranking nor alternating signs can supply an absent option. This count applies after geometry, estimated drive and no-load travel checks, before static clearance. It cannot establish physical impossibility. On the six other cases 174 of 1,594 met the same tolerance. Stop searching the original seven pools. [CL187](../cl187_shoulder_recovery/README.md) changes the shoulder's physical recovery while preserving the target set.

Run `python -m scripts.continual.ranked_faces_score` to check movement reconstruction and scoring. The ranked_faces module takes a CPU number for native regeneration. 446 native trials used 14.93 CPU seconds excluding imports.
