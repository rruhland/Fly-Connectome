# CL288 · One early pose enables all eleven low returns with an informed follow-up

[Protocol](PROTOCOL.md) · [Trials](../../scripts/continual/common_ready.py) · [Scoring](../../scripts/continual/common_ready_score.py) · [Results](results.json)

Use the same movement toward one intermediate pose starting at the fifth outgoing packet. At the first inward packet the teacher knows whether to attempt the 57 CL274 exact-flight options over eleven low losses. For the other 74 inputs it targets the original reference at the ordinary cue, then lets CL242 issue a movement from the changed arm. Waiting instead reissues the original commands until the first inward packet. The sensor and partner trajectories remain fixed through preparation.

| Method | Low touches | Low legal | Low stable | Lost previous wins | Total legal / 85 | Stable / 85 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 0 | 0 | 57 | 49 |
| Wait | 2 | 0 | 0 | 1 | 57 | 49 |
| Common preparation | 11 | 11 | 11 | 7 | 62 | 57 |

Eight stable low rescues in A cost five original wins. Three rescues in B cost two. There was one extra ordinary gain in A. All seven displaced wins still touched the paddle. No invalid setup, and reissuing the original prefix reproduced the arm state within 6.2e−13. All eleven stable low rescues match the count for [CL274](../cl274_pre_reply/README.md)'s individual target preparation.

**Feasibility only.** Both the decision and the selected goal after the first inward packet use future information. The 62 returns are isolated choices on recorded arrivals. Earlier movement could change the camera, the previous award, and the opponent response in a live game. Test direct learned movements from public packets next.

Run common_ready from scripts.continual separately with 0 and 1, then common_ready_score under CL161 settings. Trial workers used 70.24 CPU seconds.
