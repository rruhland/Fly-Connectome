# Can the arm learn an actual corrective joint movement after seeing it succeed once?

A longer search on the original SO-101 landed a particular ball that the ordinary learner sent onto its own half. On a repeated incoming ball, giving ordinary search six memory fragments from that correction still produced the same miss. We tested a denser record of the same single paid movement. It holds the visually estimated incoming flight, joint encoders, current joint reference and the individual command the successful arm actually requested at each control. Future frames, referee events and target draws are unavailable when choosing an action. The public reward and observed flight reversal identify the earlier movement after it succeeds. [Six-fragment baseline](../tt130_search_transfer/README.md)

A single-frame nearest match fired late during a different ball. Its four commands changed the opening shot and the opponent then delivered a different second ball. Its four-return game and a 13-return shuffled-control game therefore tell us nothing about recovering the original miss. Requiring three consecutive locally matching sensor states before using a command resolved this ambiguity. The arm still queries its observation on each new control and can leave the demonstration at once. The approach draws on visual imitation by retrieving actions that previously worked in comparable observed states. Our sensory representation and motor readout use no backpropagation. [Single-frame test](games.json.gz) · [Sequence recognition rule](sequence.protocol.json) · [Pari et al., RSS 2022](https://www.roboticsproceedings.org/rss18/p010.pdf)

| Same replayed physical second ball | Arm returns in the game | Opponent returns | Reproduced the successful teacher's outgoing shot |
| --- | ---: | ---: | --- |
| Ordinary motor bank | 1 | 2 | No |
| Recognize the recent sequence and use the learned commands | 4 | 5 | Yes |
| Recognize the sequence but shuffle its command assignments | 2 | 3 | No |

The aligned readout used 27 locally selected commands, first differed from ordinary control at tick 192, and produced the same opponent contact and following bounce as the teacher. The shuffled control also rescued the repeated ball, but with a different outgoing shot. Independent native replays reproduced all three games with 8,444 clearance checks and zero penetrations. This demonstrates one-shot recall of the specific motor response. Transfer to new shots requires the twelve held reply streams, which count all draws. [Physical comparison](exact.json) · [Trained response](response.npz)
