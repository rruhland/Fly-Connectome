# CL2109 · What happens in 48 more random matches?

**The median stayed at eight across 48 complete games, 40 past two and zero immediate losses.** The first 24 had a median of eight and the next 24 had 7.5. This is one chronological stream without resets of experience between games. This confirms useful length on varied synthetic starts. It is well short of the 30 median and 100 verified streak objectives. No draw from the reserved measured launches, match against a person or physical-arm test.

| Player | Median | Past 2 | ≥10 | ≥30 | Best | Immediate | Total | Opponent replies |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [CL2095](../cl2095_rally_continuation/README.md) updating | 8 | 40 | 19 | 2 | 39 | 0 | 526 | 524 |
| Same player frozen | 8 | 38 | 19 | 0 | 26 | 1 | 425 | 424 |

Updating scores in order, including [the longest game](carry-1.json.gz)

```text
30 39  9  8 21  7  8 15  5 29  1  8  7  4  3  1 10 20 18  2  3 27  1 19
 7  2  8 20  9  2  7  9 24  6 15  2  5  7  3  5  2 23  4 10 17 17 14 13
```

- **Effect of carrying experience.** Longer on 22 starts, shorter on 13 and tied on 13. Total gain 101, +69 in the first half and +32 in the second, +77 after removing the best change. Seven new streaks of ten or more, seven displaced. Two gains across two with no displacement. Of 40 games with differing actions, the first differing award by itself rescued two returns and cost one. The two roles played different subsequent balls. Update counts ended at 560, 755 and 181 vs initial frozen 0, 183 and 0. Equal medians fail the prespecified online advantage criterion.
- **Distribution.** The [shell law](../cl2098_new_matches/README.md) produced median 5.53 m/s across 48 first feeds to the opponent, 90th percentile 7.07. [CL2100](../cl2100_rally_random/README.md) strict was 5.11 and 6.03. Actual incoming first shots clustered at similar speeds, median 4.52 vs 4.49. The 524 later online shots had median 4.31 vs 4.33. The 24 compact starts had median 7.5 and 21 past two. Lateral median 8.5 and 19 past two. The public cue and processed optical pipeline are unchanged. Broader far-side feeds had little effect on the pace of play.
- **Fast changes.** Across 474 consecutive replies after initial deliveries, 308 changed lateral position by over 20 cm, 247 changed depth by over 25 cm and 278 changed forward speed by over 1 m/s. Median changes were 27.5 cm, 26.2 cm and 1.24 m/s with 1.73 s between near bounces. Native partner replies covered 99.62% online and 99.76% frozen. Three recorded fallback choices on each. Opening repairs are not fully exposed. Two unavailable feeds in each role. Opponent misses led to additional serves with no credit or loss of prior count.
- **What to fix.** All 50 playable online openings earned credit. Of 48 arm failures, 13 were rejoining, 11 low, seven wide, six high front, five wait, three high rear and three high rejoin. Eight low failures involved contact. The learned wide movement went 135/139 with 126 additional legal returns on the next opportunity. The three unsupported by that readout all failed with the older movement. Improve the options after a previous swing and transfer the successful wide drive to other positions.
- **Verification.** Both [online](carry.json) and [frozen](frozen.json) independently replayed with complete public reissue. Zero unsupported commands or overlapping samples. Minimum sampled clearances 10.20 and 9.31 mm. Measured normalized jerk 941 vs 931 s⁻², rapid turns 4.80 vs 4.49/s, issued jerk 2147 vs 2143 on the unequal histories. On the shared research machine 11,306 of 59,041 online reads ran late, p99 76.7 ms. This is a simulation-time score. 2,843.78 production CPU seconds including replay and scoring. Prefix caches permit independent witness work while play continues. Repeated initialization and diagnostics add overhead. Cut files are offline only. Numbers at ten include exactly ten, unlike the strict greater-than field in the legacy summary.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rally_boundary109.py) · [Tests](../../tests/test_rally_boundary109.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rally_boundary109 seal
taskset -c 0 .venv/bin/python -m scripts.continual.rally_boundary109 play
taskset -c 0 .venv/bin/python -m scripts.continual.rally_boundary109_audit carry
taskset -c 0 .venv/bin/python -m scripts.continual.rally_boundary109_audit frozen
taskset -c 0 .venv/bin/python -m scripts.continual.rally_boundary109_score
.venv/bin/python -m pytest -q tests/test_rally_boundary109.py
```
