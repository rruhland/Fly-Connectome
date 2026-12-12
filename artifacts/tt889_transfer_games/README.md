# Live practice with the transferred movement adjustment

[Design](protocol.json) · [Pilot](pilot.json) · [All 24](summary.json) · [Code](../../scripts/experimental/tt889_transfer_games.py)

**Fourteen of 24 reached 30, up from twelve.** Five previously shorter games reached the cap and three previously above it failed earlier. The fixed movement preference learned on TT886 adjusts the active joint drive, with ongoing online timing and left skill selection. All games were played from launch with actual camera, encoder, partner and native physics. Historical TT614 and TT708 assignments. Capped practice cannot qualify the player.

| Historical roster | Prior TT861 capped at 30 | New live capped at 30 |
|---|---|---|
| TT614 | 30 0 15 30 0 21 16 13 30 30 14 9 | 30 0 30 30 0 18 30 3 30 21 30 24 |
| TT708 | 4 30 22 7 30 30 30 30 30 30 30 0 | 12 30 30 30 30 1 30 30 30 4 30 0 |

The first six assignments in each row gave seven reaching the cap vs five. The protocol described the comparison count as six in error. Its threshold of seven stood. Capped legal returns went from 219 to 241. The extension earned 262 in both conditions. Pooling gives **503 vs 481** and the same three immediate failures. All 489 shots due a response were answered. Exclude the 14 final capped shots from reply rate. Controls already existed and used their own original memory. The new player started each block of three from the same TT872 endpoint. The comparison mixes memory and movement differences and cannot establish a causal learning advantage.

The player adjusted 45 shots. The ordinary logs captured 41 and a [release audit](../tt903_release_audit/README.md) verified four more slow adjustments. Under a reactive opponent one successful adjustment can change every remaining shot. The game that dropped from at least 30 to one used braking on its winning opening and centering on the following loss. A separate [fresh evaluation](../tt892_fresh_adjustment/METHOD.md) tests complete games and includes the previous player with identical starting memory.

Use `python -m scripts.experimental.tt889_transfer_games 0` through worker 3 then `report`. Repeat with final argument `1` for the extension and its report. Cost 689 worker CPU seconds.
