# CL686 · Matching the phase of camera evidence hurt live play

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/evidence_games.py) · [Verifier](../../scripts/continual/evidence_games_score.py) · [Evidence](results.json) · [Tests](../../tests/test_reply_history.py)

We kept the 140 stable CL673 motor examples and fixed acquired inverse with encoder feedback. In 104 examples the fifth rising observation was available to revise position before the forecast. This uses the recorded approach from the original player and checks the contact boundary. Readiness, direction and initial forecast are assisted. Four arms each started the first eight CL624 development games. Native witness replay checked the 32 full games, public commands, events and score. In all three variants the first differing command coincided with the first revision in each game.

| Change | Streaks | Total | Median | Updates available |
|---|---|---:|---:|---:|
| Both memory and query | 3 1 3 2 0 2 2 1 | 14 | 2 | 18 |
| Hold | 2 1 4 1 2 5 3 2 | 20 | 2 | 22 |
| Query alone | 2 3 9 2 0 2 2 5 | 25 | 2 | 26 |
| Rotate changes in memory | 3 1 3 1 6 4 3 2 | 23 | 3 | 26 |

Matching moved from +1 to −7 vs hold across halves and lost an opening. Stop. The query-only total ties hold after removing the largest gain. No promotion. No opponent misses in 82 replies. On the paired arm 11 of 14 replies changed multiple dimensions, four consecutively. All except one used the first choice. Policy p99 1.72 ms, full parallel simulation loop p99 23.98 ms with 183 of 2,569 above 16.67 ms. These timings omit physical capture and communication.

Run `python -m scripts.continual.native_batch evidence_games 0 1 2 3`, repeat with 4–7, then `python -m scripts.continual.evidence_games_score`. Primary implementation and verification. CPU 399.07 s.
