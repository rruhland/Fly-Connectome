# CL1606 · The approach to Ready reveals the actuator on moving starts

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/ready_transient.py) · [Replay](../../scripts/continual/ready_transient_play.py) · [Results](results.json.gz) · [Tests](../../tests/test_ready_transient.py)

**On the final visit, Ready favored the right prior response on 20 of 20 moving preparations. Eight stationary preparations gave no information. The player gained zero powered contacts over masking that evidence.** Keep the actuator diagnostic. The earlier recognition failed its play requirement.

## What the motor could see

[CL1604](../cl1604_body_order/README.md) changed the shoulder and elbow response at matched static gain, defeating the resting key used by [CL1540](../cl1540_ready_response/README.md). Replay the actual 60 preparatory writes after the previous recorded idle command. Reproduce all 61 quantized three-axis readings per offer, including the first observation after preparation. Replace only the actuator, leaving those same commands in force. The initial and final readings were identical across actuators on every offer. On 44 of 48 offers a difference appeared on the second or third interval, about 67 or 100 ms after movement began. Peak differences ranged from two to five counts. This included all eight first offers across the two laws. The other four were 155515 and 155523 on both laws, already at the reference.

Score each candidate's predicted position during Ready. Subtract the expected movement at its own settled gain using the fraction of command travel at each write. This makes pure static gain differences irrelevant on a ramp. Use the summed mean absolute count error clipped at four per joint as initial evidence in [CL1602](../cl1602_response_revisit/README.md) attention. Continue normal updates on the candidate's own commands. The response estimate enters the unrestricted CL1600 readout. No extra probe was issued. For the comparison of prediction errors only, use each observer on identical past and current masked actions.

## Returning after an interruption

On the last two attempts in orders 010 and 101, 28 of 32 offers activated. Count a preference when mean weight per stored example from the current arm exceeds mean weight per example from the other arm, before observing any response to active commands. The first changed pitch command was on decision three in 14 cases. In 18 cases the change came within six decisions. The eight stationary cases produced identical commands throughout. Reversing scores permuted past responses only, leaving the local model and ongoing updates intact.

| Estimate | Six early intervals MAE ° | Last visit hits | Pairs | Rapid measured turns | Peak 500 ms hold travel ° | All orders hits / pairs |
|---|---:|---:|---:|---:|---:|---:|
| Ready evidence | .06141 | 23 | 3 | 7 | 3.016 | 320 / 50 |
| Reverse association | .08285 | 24 | 4 | 7 | 3.252 | 318 / 50 |
| Mask Ready | .06750 | 23 | 3 | 7 | 3.066 | 321 / 59 |
| Uniform | — | 23 | 3 | 7 | 3.165 | 310 / 48 |
| Frozen table | — | 23 | 4 | 6 | 3.256 | 300 / 64 |
| Local only | — | 23 | 3 | 7 | 3.079 | 316 / 60 |
| Pooled | .06694 | 24 | 4 | 7 | 3.183 | 321 / 47 |
| Latest only | .10030 | 25 | 4 | 6 | 3.252 | 328 / 54 |

The first offer back scored ten hits in every role. Latest gained on 155515 constant in order 010 with no preparation motion and on 155506 combined in 101 where, despite an informative preparation, the reversed association also beat Ready. Across 384 offers, Ready added ten hits and displaced eleven vs masking. No role reached three powered hits in the full set. Release identities repeat across laws and orders. A forced hold and its measured travel remain part of each replay.

These forks hold the former player's preparation, camera, permission window and other axes fixed. Only the pitch feedback and contact simulation follow each new movement. The [public Desk 65 joint logs](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv) contain zero pre-activation reads on all 18 activations. The last eight have two or three earlier optical reads, and each first recorded pitch step exceeded the current seven-count opening limit on at least one joint. They cannot validate this inference on hardware. [CL1610](../cl1610_ready_drive/README.md) practices on observed Ready movement directly.

Run `python -m scripts.continual.ready_transient_play` with output absent. Masking and deletion reissued the CL1604 records exactly. CPU 55.96 seconds. An initial 58.88-second run counted four uniform ties as preferences through floating-point rounding on unequal group sizes. Preserving exact uniform values fixed the summary. Both runs had identical actions, encoder histories and grades.
