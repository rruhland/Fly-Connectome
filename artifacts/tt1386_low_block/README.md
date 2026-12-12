# Earlier lowering produces a transferable block on a few fast left shots

[TT1375](../tt1375_rim_audit/README.md) suggested that three previously successful movements depended on catching the rim. The [new block](../../scripts/experimental/tt1386_low_block.py) starts lowering the shoulder and elbow together at swing onset. The base and wrist follow a smoothed camera crossing estimate through control ten. TT1065 supplies the body calibration. Commands use bounded increments of five joint references. The gripper stays fixed.

Seven failed approaches supply practice. Each sees a 30° static suggestion and 64 low-discrepancy combinations of tilt, base lead, wrist roll and bend rate. Use legal reward with a half-point bonus for legal interior hits and a 0.06 penalty for missing contact entirely. Interior here means projected ball offset at most 65 mm in the native approach record. The simulator labels are for training only. The direct rule executes one set of parameters and never evaluates alternatives in play.

| Historical approaches | Incumbent | Static | Practiced | Practiced with fixed roll adjustment |
|---|---:|---:|---:|---:|
| TT1303 practice | 0/7 | 1/7 | 4/7 | 4/7 |
| TT1303 remainder | 0/3 | 1/3 | 2/3 | 2/3 |
| TT1280 transfer | 4/15 | 2/15 | 4/15 | 6/15 |

All four original practice wins were interior. Different choices could return each of the seven practice balls. The selected rule traded one prior win for a new return on TT1280, missing its two-net-gain threshold. [Live replay](../tt1387_native_block/README.md) checked that the improvement on the three remaining TT1303 cases survived.

The last column is a [follow-up](../tt1388_block_direction/README.md) designed after seeing transfer errors. The same 18 approaches therefore count as development. [Complete games](../tt1397_block_witness/README.md) test different opening assignments.

[Protocol](protocol.json) · [All outcomes](summary.json) · [Tests](../../tests/test_tt1380_motor_history.py)
