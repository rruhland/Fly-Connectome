# CL642 · Public camera evidence for different movements on the same shot

[Protocol](PROTOCOL.md) · [Native camera replay](../../scripts/continual/paired_vision.py) · [Audit](../../scripts/continual/paired_vision_score.py) · [Results](results.json) · [Tests](../../tests/test_paired_vision.py)

The [CL636](../cl636_action_sense/README.md) branches stored encoders, commands and outcomes. Only the historical path had public camera observations. Replay two other paths from the start of the actual game up to each intervention. Restart the public tracker at the intervention. Select the sixth demonstration used in CL640 and the most distinct of the first five by cumulative requested reference change before forecast. Keep all 70 arrivals across 32 launches. Both native outcomes agreed with the archived award on every pair. Checked 6,111 joint and reference samples on replays plus 3,039 from original games. The historical camera remained active from the start of each point.

| Source | Legal | Readable velocity on legal | Readable velocity on fault |
|---|---:|---:|---:|
| Sixth | 50 | 50 / 50 | 9 / 20 |
| Alternative | 32 | 32 / 32 | 24 / 38 |
| Historical | 38 | 38 / 38 | 20 / 32 |

The alternative rescues only two sixth-branch faults and loses 20 wins. The valuable observations are paired consequences. In 54 cases both camera records give a [CL369](../cl369_public_lesson/README.md) velocity, including 36 with identical awards. Missing observations are concentrated in faults. Do not substitute engine velocities. An additional early projection from the first two adjacent outgoing packets puts 30 of the 120 legal movements below net height, including 13 of 50 sixth-branch wins. This rules it out as a dependable absolute warning for this test.

Run `python -m scripts.continual.native_batch paired_vision 0 1 2 3` then `python -m scripts.continual.paired_vision_score`. Primary collection and verification. Independent optic_critic checked recoverable wins. Recorded CPU 417.23 s.
