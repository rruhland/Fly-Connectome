# Right wrist steering under live feedback

[Plan](protocol.json) · [Scope correction](memory-type.json) · [Results](summary.json) · [Controller](../../scripts/experimental/tt943_wrist_steering.py) · [Runner](../../scripts/experimental/tt943_memory_type.py)

At each of the thirteen TT942 alerts, subtract a bounded proportional correction from wrist roll drive from +7 through +13, maintaining ongoing camera and body feedback. Compare zero and reversed correction. Reissue every tape. The first attempt failed the original command check at +10. TT919 temporarily changed the memory class that TT788 and TT806 check to enable their corrections. Using the class of the current branch restores the original commands. Keep the initial two files for provenance. All results below are from the new checked files.

| Historical course | No change | Steer | Reverse |
|---|---:|---:|---:|
| TT894 | 1/10 | 2/10 | 0/10 |
| TT919 | 2/3 | 2/3 | 1/3 |

Steering saved two misses and lost one win. Stop this correction. All 39 trials and independent command reissues used 140 CPU seconds. To repeat, run `python -m scripts.experimental.tt943_memory_type run 0` with slots 0, 1 and 2, then `report`.
