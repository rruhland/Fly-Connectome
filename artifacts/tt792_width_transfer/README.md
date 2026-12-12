# Third historical test of the wide response

Start with the same 48-game memory and every assignment from [TT786](../tt786_fresh_clock/README.md). The original scores were known. Each controller updates on the awards it actually earns. After divergence the policies can face different incoming sequences.

| Controller | Median | Total | Zeros | Compact median | Lateral median | Lateral total | Reached 30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original TT786 | 17.5 | 831 | 1 | 47 | 8 | 102 | 9 |
| TT788 combined | 22.5 | 878 | 1 | 47 | 10 | 149 | 10 |
| Add TT789 brake | 17 | 900 | 1 | 56 | 7.5 | 99 | 9 |

**Keep TT788 as the development reference.** It improved the lateral median on all three historical rosters. This measure still reaches only 9.5, 13.5 and 10. Here, three first disagreements rescued actual faults with zero losses. Assignment index 23 accounted for 44 of 47 extra returns. The physical opponent replied to 875/878. The immediate failure on index 1 remains. The eight modified games ran live. The other 16 reused the original record only after complete command and activation checks.

The broader brake earned more returns in aggregate, but the gain concentrated in compact play and it failed its lateral requirement. Stop. The two arms used 174 and 299 CPU seconds.

[Protocol](protocol.json) · [Audit](summary.json) · [Code](../../scripts/experimental/tt792_width_transfer.py). Run `python -m scripts.experimental.tt792_width_transfer combined`, repeat with `depth`, then `report`. Use the combined arm's own trace and memory. Through its context the physical game is `M.resolve('combined',i)[1]`.
