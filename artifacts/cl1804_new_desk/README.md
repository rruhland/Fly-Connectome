# CL1804 · Earlier size measurements recovered three extra readings and admitted nine extra substitutes

**Keep the camera memory out of control.** On 96 new simulated descents the ordinary tracker was blank on 48 of the 192 exposures examined. Using the four nearest earlier appearances recovered eleven of those 48, up from eight. On every newly recovered image a displaced alternative passed too. The gain disappeared on removal of earlier area information.

[Image generation](../../scripts/continual/new_desk_images.py) · [Replay and comparisons](../../scripts/continual/new_desk_score.py) · [Gripper view on the same falls](../cl1805_gripper_line/README.md)

## What the observations contain

Eight independent sequences with two different installations apiece. Four drops and one held observation on A, four drops and a hold on B, then return to A with five new offers. The camera optics, tone response, illumination, sphere shading, time lag, drift, gains, compression and obstruction vary across the roster. Preserve the [CL1797](../cl1797_side_response/README.md) reader and [CL1799](../cl1799_camera_reuse/README.md) retrieval. The current appearance and area come from earlier delivered marks. Only genuine observations can teach. Evaluate the last two full exposures before possible first contact. Remove the exposure before those two on half the drops. The learner receives neither omission labels nor the contact clock. A blind spot in the ordinary tracker is required before any replacement can count.

The ordinary tracker returned 144 centers including seven outside half the projected radius. In 192 independent substitutions of each kind, ordinary detections remained on five empty scenes, 177 still balls, 137 nearer and 147 farther balls. A detection here is just a mark. It need not pass the rest of the phase or control checks. The displacement is 40 mm along the viewing axis, referenced to the same optical prefix. There are two displaced images for each real exposure. Report accepted replacements only when the ordinary reading was absent on that particular challenge image.

| Older evidence | Good / false on blanks | Available before contact | Good on A → B → A |
|---|---:|---:|---|
| Current drop only | 8 / 7 | 2 | 1 → 6 → 1 |
| Four nearest | 11 / 16 | 4 | 1 → 7 → 3 |
| Last four | 10 / 14 | 3 | 1 → 6 → 3 |
| Erase at change with installation label | 12 / 15 | 5 | 1 → 7 → 4 |
| Remove earlier area | 8 / 7 | 2 | 1 → 6 → 1 |
| Remove earlier response curve | 11 / 16 | 4 | 1 → 7 → 3 |
| Shift appearance keys | 9 / 12 | 3 | 1 → 6 → 2 |

No erroneous centers on the genuine blanks. All 16 false recoveries with four nearest were displacements, eleven nearer and five farther. No empty or stationary challenges passed the recovery rule. No recovery on the 48 held views. Relative to erasing at changes, retrieval lost one good reading and added two new incorrect ones on returning to A. The grouping is by exposures, with substantial dependence between the two on each drop.

## Where timing and visibility matter

* At the first offer of each block the learner recovered 2/11 blanks. Across offers following the imposed gap it recovered 4/25 and with the prior frame intact 7/23.
* More than 1% of projected area was obstructed in 16 blanks. Only one was recovered, vs ten of 32 less obstructed.
* Only 40/192 genuine exposures and 9/48 blanks arrived by the first possible contact. Median lead was **−25.3 ms**, including an assumed 9 ms processing allowance and polling. This is a simulated deadline. Later readings can matter on a subsequent arc. The rendering cost and the assumed processing allowance do not measure performance on a physical camera host.

Passive test, no arm motion or actual release permission. CPU 128.34 seconds.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/new_desk.py) · [Tests](../../tests/test_new_desk.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.new_desk_images 0 8 1
.venv/bin/python -m scripts.continual.new_desk_score
.venv/bin/python -m pytest -q tests/test_new_desk.py
```
