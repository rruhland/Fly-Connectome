# CL1536 · Can a remembered arm survive thirteen movements?

[Protocol](PROTOCOL.md) · [Memory and control](../../scripts/continual/arm_recall_distinct.py) · [Results](results.json.gz) · [Tests](../../tests/test_arm_recall.py)

**Keeping distinct responses recovered direct examples at seven of eight simulated switches.** The final prediction score selected a copy from the returning room on six. The corresponding action test lost one hit at the switch and regained it on a subsequent attempt.

[CL1533](../cl1533_arm_recall/README.md) saved one entry per completed movement. Before the next first drop in that same simulated room, its nearest earlier direct example was 13 indices old. Keeping the latest 12 always removed it. With the same budget, compare erasing the older member of the nearest pair of response vectors. Entry tags here identify the source of the most recent training movement for audit only. An entry can also contain indirect learning from earlier sources.

| Storage | Same room available / selected at end | First five error ° | First movement error ° | Following movement error ° | Desk first movement error ° |
|---|---|---:|---:|---:|---:|
| Latest twelve | 0 / 0 | .08242 | .04288 | .03285 | .10088 |
| Distinct twelve | 7 / 6 | .08039 | .04029 | .03069 | .10235 |
| All | 8 / 6 | .08174 | .04067 | .03066 | .10166 |

On recorded motion, the first three error columns refer to eight simulated switches or their immediate successors across blocks two and three. The last column uses only two returns to Desk. None selected the physical record on either immediate return, although all selected one on all ten subsequent physical movements. The criteria for early and overall prediction gain were missed. Scoring uses all read intervals.

On [CL1534](../cl1534_recalled_action/README.md) CL1519 simulated action replay, first-back hits were 9, 8, 9 and following hits 8, 9, 9. Overall totals were 24, 24, 25 and rapid measured turns 26, 25, 24. The latest-twelve reference reproduced all earlier interval errors, requested pitch steps and counts. Changing retention did not improve hits immediately after a switch. This does not test new skills or real control.

Run `python -m scripts.continual.arm_recall_distinct` with output absent.
