# CL677 · Additional table play interfered with first-drop transfer

[Protocol](PROTOCOL.md) · [Checkpoint construction](../../scripts/continual/game_transfer.py) · [Verification](../../scripts/continual/game_transfer_score.py) · [Tests](../../tests/test_game_transfer.py) · [Results](results.json)

Take one sequence of eight [CL641](../cl641_follow_games/README.md) online table games. Reconstruct the player's commanded and measured movements from public inputs, including failed attempts. Interrupt that history at four checkpoints and use the same joint statistics for each new drop. Compare to initial table practice, which already includes 560 movements. The visual model and response trained at the table are unchanged across checkpoints. All arms continue learning within each drop. There is no earlier bounce practice and no cross-drop update.

| Active games after practice | [Left](../cl671_first_response/README.md) | [Right](../cl676_background_memory/README.md) | Total | Difference excluding best paired release |
|---|---|---|---:|---:|
| 0 | 5 7 12 2 | 2 11 8 10 | 57 | — |
| 1 | 5 5 13 7 | 12 5 8 10 | 65 | −2 |
| 2 | 6 6 11 7 | 13 6 8 10 | 67 | −2 |
| 8 | 3 5 7 6 | 4 4 9 8 | 46 | −13 |

Eight games cost five flights on the left and six on the right compared with practice. They cost 13 on normal delivery and gained two with missing first detections. The gain after two games concentrates on the first release, +1 and +11 on the two cameras. The paired exclusion test fails. Schedule also covaries with release and body settings. Do not choose a game count from this panel or interpret the schedule contrast as causal. These are four release conditions observed twice and one active training stream.

Relative to practice, the extra game evidence first changed commands at indices 8–14 depending on release and checkpoint. All 32 drops resolved before the cap, with early stereo and measured motion 12.5–70.83 ms before contact in simulation. The only shared statistics changed between checkpoints are the arm inverse fit from action history. Its labels are the learner's own actions. The experiment shows interference with transfer on this stream. It does not tell us whether the cause was the number, scale, distribution or behavioral quality of the new examples. A new architecture should test those alternatives directly.

Use the same local simulation profile. Run `python -m scripts.continual.native_batch game_transfer 0 1 2 3` then `python -m scripts.continual.game_transfer_score`. Reused the verified two-game recordings and generated 24 matched simulations with native verification and public reissue. Recorded CPU 299.16 s.
