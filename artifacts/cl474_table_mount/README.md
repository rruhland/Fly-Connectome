# CL474 · One table contact measured the new tool before a drop

[Plan](PROTOCOL.md) · [Implementation](../../scripts/continual/table_mount.py) · [Verification](../../scripts/continual/table_mount_score.py) · [Evidence](results.json)

Use the first opening from each [CL370](../cl370_single_lesson/README.md) log. All three are legal responses to 11405. The estimator reuses the public cue and clock, the learned body map, observed joints and ball motion through 12 ticks beyond rounded arrival. It projects the velocity change onto the nominal blade normal and the tangent for wrist roll. Apply the measured change to the sensory model of [CL460](../cl460_six_seconds/README.md), using the same staggered RGB, quantized encoder, limited command and six-second protocol. The release is mirrored. No learned bounce actions, new practice, supplied landing, height or static survey. The alignment model assumes one rotation about a known axis and a physically unchanged attachment across games.

| Mount | Estimate | Carry | No angle | Fixed 3° with measured sign | Opposite | Stationary |
|---|---|---:|---:|---:|---:|---:|
| Nominal | −0.021° | 7 | 7 | 3 | 8 | 3 |
| +6.303° | +5.997° | 1 | 1 | 1 | 1 | 1 |
| −6.303° | −6.055° | 1 | 1 | 1 | 1 | 1 |

**No gain on the tilted tools.** The first changed write relative to no angle was at tick 10 on both. The first contact occurred on step 13. With the correction the face still tilted 5.49° and 5.45° from vertical at that instant, compared with 6.22° and 6.39° without. The angle refers to the blade normal. The measurement was accurate but its action came late. Test moving the command frame itself in [CL476](../cl476_tool_coordinates/README.md).

CL460 settings. Run `python -m scripts.continual.native_batch table_mount 0 1 2` then `python -m scripts.continual.table_mount_score`. Native independent reissue plus public replay. Primary, 125.23 worker CPU seconds.
