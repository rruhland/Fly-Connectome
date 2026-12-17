# CL431 · Starting the movement from estimated camera lag

[Plan](PROTOCOL.md) · [Controller](../../scripts/continual/phase_preview.py) · [Audit](../../scripts/continual/phase_preview_score.py) · [Results](results.json) · [Tests](../../tests/test_anticipatory_path.py) · [Earlier comparison](../cl430_anticipatory_path/README.md)

CL430 showed a cost to waiting under delay and a cost to moving too soon under ordinary vision. Integrate the simpler projection with CL428's learned visual timing. In each game compare the red region of the paddle in the same stereo images as the ball against a learned model of paddle movement from joint readings. Adjust the estimated lag from changes in those signals. When the movement cue is predicted to have occurred by now, begin issuing rates from the acquired CL404 motor. Update the forecast as observations arrive. When the ordinary cue becomes available, reconcile the attained reference history with that of the latest readout as timing estimates change.

Rerun all four CL428 players including the matched fixed and reset controls on the same sixteen development launches per player. No delay label or time stamp to the policy. Fixed starts and stays at four cycles. Reset starts at four after every game. Carry and latest retain timing across starts. Latest retains its last estimate until it has another informative pair. The four blocks have 133, 67, 0 and 133 ms of camera delay. Prior demonstration learning, body calibration and specialized recovery remain. Only visual synchronization adapts in these games. No change to standard play.

| Timing | 133 ms | 67 ms | 0 ms | 133 ms again | Total | Median | Best | Immediate failures | Earlier vs waiting, delayed / ordinary |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Carry | 6 | 14 | 11 | 10 | 41 | 2 | 11 | 2 | +17 / −1 |
| Reset each game | 7 | 14 | 26 | 7 | 54 | 2 | 13 | 3 | +17 / +9 |
| Fixed | 4 | 14 | 0 | 3 | 21 | 0.5 | 11 | 8 | +6 / 0 |
| Latest informative pair | 7 | 6 | 12 | 10 | 35 | 2 | 6 | 2 | +5 / −2 |

**Keep the reset integration as an experimental control.** It earned 54 vs 28 for the reset player that waited in CL428. The positive-delay improvement remained eight after dropping its strongest gain. It saved two openings and displaced none. Of 70 cues, 43 had earlier commands. The undelayed total included individual streaks of 13 and eight. These sixteen starts and their order have development exposure. No ordinary performance claim on a fresh panel.

**Carrying longer memory failed.** Carry improved from 25 to 41 vs waiting with the same memory. It saved three openings and displaced none but cost one return on the zero-delay block. Carry and reset earned the same 28 returns on the twelve delayed starts. Carry had one fewer immediate failure and 13 fewer total returns than reset. The block for which fixed got zero is particularly important to the comparison with adaptation. No evidence here of improved cross-game learning. The controller still uses a specialized recovery, a fixed acquired movement library and a public trajectory forecast. The independent variable is the timing of that movement. Continue to require gains on other inputs and preserved ordinary play.

All roles received the unplayable feed in game index 13. Each restarted at zero. No opponent misses on legal arm shots in the four runs. Shared launches and identical stretches of play preclude interpreting these as independent trials of a 99% reply probability.

Carry saw 30 multi-axis changes and 16 consecutive changes. Its policy used 1.35 ms p99 with zero of 6,133 calls late, but the camera and policy together took 46.15 ms p99 and missed 1,870 deadlines. Reset had 45 multi-axis changes and 30 consecutive changes. Its policy used 2.00 ms p99 with two of 7,527 calls late. Full loop p99 was 54.74 ms with 2,408 late. Concurrent rendering. No real-time claim.

Reissued all four arms from recorded public inputs, including estimated ages, early command histories and every command. Replayed the 64 native trajectories including joint readings and score events. No regeneration of optical frames during replay. The initial comparison script resolved the waiting directory inside the new player's patched context and compared each arm to itself. The raw scores exposed the problem. The corrected audit binds the old root first, asserts different paths and checks all historical streaks against CL428's summary before computing differences. The resulting deltas agree with the independent direct comparison of raw logs.

Under CL161 settings with `PYOPENGL_PLATFORM=egl`, run `python -m scripts.continual.native_batch phase_preview 0 1 2 3`, repeat for 4 5 6 7 and run `python -m scripts.continual.phase_preview_score`. Primary design and implementation. The 64 games and native replay used 801.68 worker CPU seconds, 208.13 and 107.66 s elapsed respectively, excluding scoring. A separate independent review by next_design proposed the future opponent observation test in the [handoff](../../docs/reconstruction/2026-12-17-open-architectures.md#research-review-after-cl431).
