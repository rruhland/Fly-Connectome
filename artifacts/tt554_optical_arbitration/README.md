# Learning when a second stereo exposure should change the movement

The direct arm saved two previously missed, physically matched balls on the 24 TT537 starts, including a second ball that became a 12-return streak. On 24 earlier TT489 starts it lost one formerly paid opening. The frozen optical correction raised one median and lowered the other. Original TT503 remains the reference.

| Whole streaks | Sensor used by the same direct arm | Median | Legal returns | Physically answered | Immediate faults | Best |
|---|---|---:|---:|---:|---:|---:|
| TT537, 24 | Original 30 Hz | 1 | 109 | 109 | 4 | 22 |
| TT537, 24 | Every accepted extra exposure on approach | 4 | 144 | 144 | 4 | 37 |
| TT537, 24 | Learned use of extra exposures | 3 | 83 | 83 | 3 | 12 |
| Earlier TT489, 24 | Original 30 Hz | 4 | 118 | 117 | 0 | 18 |
| Earlier TT489, 24 | Every accepted extra exposure on approach | 2.5 | 101 | 100 | 3 | 21 |
| Earlier TT489, 24 | Learned use of extra exposures | 3 | 106 | 104 | 1 | 15 |

**What the camera learned.** The arm can compare its ordinary between-frame estimate with a second real outside stereo exposure. Four older optical traces supplied a self-supervised target. Each candidate predicted the position in the next actual even-clock stereo exposure. The rule summarized the median improvement separately by release and by visible disagreement. A turn in measured flight direction or a position difference greater than 1 cm qualified for using the extra image. Ordinary small discrepancies did not. A valid supplemental estimate could also fill an absent original estimate. The three group definitions and the 1 mm minimum gain were chosen engineering parameters. They used no game rewards, native position, anticipated interception point or teacher action.

On four other fixed optical traces with 127 comparable incoming odd clocks, the learned rule passed through five of the 106 supplemental readings available when the original track existed. Mean position error fell from 8.90 to 7.40 mm and velocity error from .521 to .362 m/s. Accepting all 106 gave 7.15 mm and .364 m/s. All treatments used the same direct joint controller. Extra exposures still cost rendering time even when the motor kept the original estimate. [Optical fit and independent audit](calibration.json)

**What the arm kept and lost.** We first played eight assigned full streaks from each historical panel. The learned median increased on both, with zero new immediate faults on the retention panel. We then extended to the other 16 starts on each original roster. These are retrospective whole-game comparisons with a conditional extension. A new representative qualification would need independently enrolled starts. On all 24 TT537 starts, compact and lateral medians changed from 1 and 1.5 to 3 and 2.5. On the older 24 they changed from 2.5 and 4 to 3.5 and 3. Changing a legal stroke changes the opponent's physical reply, so long-streak differences generally cannot be attributed to saving the same incoming ball. The two won points on the learned earlier-panel score contributed their earned legal returns and permitted the next proper opening under the prescribed carry rules. [First eight per panel](results.json) · [All scored games and matched arrivals](results-24.json)

Independent native playback drives the arena using only the signed joint commands. It checks every stored event and placement, the initial measured opening, official point carry and CAD clearance. The first matched rescue moved 3989 from one return to 12, with all replies powered. The formerly paid 5049 opening ended at zero. [Signed native comparison](signed-comparison-24.json)

Reproduce with the project Python, standard EGL environment and `PYTHONPATH=src:.`. Run `python -m scripts.experimental.tt554_optical_arbitration fit`, then `play` and `report` in the same module. Use `play --extension` and `report --extension` for the remaining starts. Run `python -m scripts.experimental.tt554_optical_witness --extension` for the independent signed reissue.
