# CL1602 · Recognizing a familiar arm without a setup label

[Protocol](PROTOCOL.md) · [Online learner and evaluator](../../scripts/continual/response_revisit.py) · [Results](results.json.gz) · [Tests](../../tests/test_response_revisit.py)

**The learner recovered the original arm's response from motion within a few reads. This did not earn another hit.** On the last visit it scored 23, tying local learning and trailing both pooled updates and deletion by one. There is no demonstrated play benefit from recalling the first encounter.

## Learning from each activation

Keep an independent three-joint response estimate after every started attempt, including missed hits. Each candidate predicts the next encoder change from the previous eight issued changes. At the next observation, subtract its mean absolute error in encoder counts, clipped per joint at four, from the candidate's accumulated score. Give a fresh, continuously updated local model the same starting score as each stored model at every activation. Use softmax weights over the scores to average response coefficients. Feed their early sums into the [unrestricted CL1600 readout](../cl1600_monotone_drive/README.md). No goal, height, hit or simulator parameter enters the response weights.

The current model and previous memories are equally eligible at the beginning. On the first changed-arm attempt the mean share of the first two memories went from .667 to .207 after six intervals and .005 after nine. On the first attempt back, the mean rose from .433 to .963 and .990 across 12 active offers. This is a simulation result for two distinct responses. A record is stored per activation. The implementation does not bound memory use for long histories. Measured computation of read and acceptance on these short histories was .080 ms median and .858 ms p99 for addressed memory. This excludes episode setup, rendering, vision, motor readout and simulation.

## Paired histories

[CL1601](../cl1601_recurrent_drive/README.md) had four nominal installations. Swap shoulder and elbow response shapes while preserving individual static gains, initial posture, Ready offset and direction of the simulated settling disturbance. Run two starts with one response, two with the other and two with the first. Include both orders and both impact laws. Hold the archived optical history, activation, expiry and other axes fixed. Use the new commands for the actuator and impacts. The same 24 releases are reused. Four offers per visit are inactive on visits two and three. Launch direction and spin reverse when the response changes. [CL1604](../cl1604_body_order/README.md) crosses the factors.

| Response memory | Initial two | Changed two | Return two | Total hits | Pairs | Rapid measured turns |
|---|---:|---:|---:|---:|---:|---:|
| Address by prediction | 16 + 9 | 15 + 16 | 10 + 13 | 79 | 14 | 19 |
| Pool all observations | 16 + 11 | 14 + 13 | 10 + 14 | 78 | 11 | 18 |
| Local only | 16 + 9 | 15 + 16 | 10 + 13 | 79 | 15 | 19 |
| Frozen table | 15 + 8 | 14 + 15 | 10 + 13 | 75 | 16 | 17 |
| Uniform | 16 + 8 | 15 + 15 | 10 + 13 | 77 | 11 | 18 |
| Latest and local | 16 + 8 | 14 + 16 | 10 + 13 | 77 | 12 | 21 |
| Delete first visit before return | 16 + 9 | 15 + 16 | 10 + 14 | 80 | 15 | 19 |

The registered last-only comparison here retained equal weight on the new local estimate and the most recent past estimate. The strict version is included in CL1604. A development check originally required even the frozen actor to match all first-episode commands. The corrected assertion compares all roles through the first decision and all updating roles through the first episode. Independent review also matched fixed and local players against CL1601 on all 48 original-body histories.

On [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65), use attempts 41–50 before scoring 51–58 chronologically. Mean absolute errors across 591 scalar encoder changes were .09620° addressed, .08688° pooled, .10464° local and .11810° frozen. The real data favor the ordinary pooled estimate among these variants. No new commands were issued to hardware. [CL1603](../cl1603_revisit_credit/README.md) holds simulated commands identical for forecast comparison and tests the consequences of individual memories.

Run `python -m scripts.continual.response_revisit` with output absent. Scored CPU 19.66 seconds.
