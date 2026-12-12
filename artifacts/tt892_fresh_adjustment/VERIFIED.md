# Independently verified 232-return rally

[Protocol](protocol.json) · [Primary game](carry-02.json.gz) · [Replay certificate](witness-02.json.gz) · [Independent verifier](../../scripts/experimental/tt872_witness.py)

Fresh start three, assignment 13480. The online learner made **232 legal returns** with 232 replies in a single uninterrupted rally. No restarts. Before replay the verifier reconstructed the memory chain and active commands for the first three games from public observations. The third game started with 174 faults and 5,680 awards, ending with 175 faults and 5,912 awards.

All 22,510 command records, native events and placement digests matched independent reissue. Full CAD checks covered 180,078 solver and terminal samples. Zero penetrations, minimum signed clearance 14.72 mm. Terminal clearance 17.95 mm. Reissue took 346 CPU seconds.

The frozen selector and timing control reproduced the commands, as did the control with both memories initially empty. Their scores reuse the verified physical game. The earlier motor without TT888 adjustments earned 51 on that start. A single rally cannot establish learning or distribution-wide performance.

Run `python -m scripts.experimental.tt892_fresh_adjustment witness 2` for the independent replay. Use the [enrollment and controls](METHOD.md) for the full comparison.
