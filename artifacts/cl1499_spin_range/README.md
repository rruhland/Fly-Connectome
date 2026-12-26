# CL1499 · How much unknown spin can one opening tolerate?

[Protocol](PROTOCOL.md) · [Fixed choices](witnesses.json) · [Results](results.json) · [Trials](trials.json.gz) · [Additional integer grid](grid.json) · [Tests](../../tests/test_spin_range.py)

**Keep the original player.** No first drop with a table-derived setup gained a powered second throughout the wider spin range. The only shared [CL1495](../cl1495_common_opening/PROTOCOL.md) solution there, 142028, went from **10.22 mm inside** the edge at ±1 rad/s around both signs to **0.65 mm outside** at ±5. The original already earned the powered second on all four first offers for each gentle and zero control. We do not know what spin a real release imparts.

One later offer on the livelier panel shows what is possible. On 142033 the common motion changed worst clearance from −11.23 to +10.38 mm and retained +10.49 mm after one extra read of delay. Modeled turns fell from 24 to 12, jerk per speed from 479 to 458 and motion after expiry from 1.66° to 0.45°. However, issued jerk per speed **rose** from 549 to 708 and modeled speed fell from 18.26 to 11.69°/s. On the original surface the corresponding edited tape had +19.96 mm clearance after delay yet failed to power the hit. The surface panels have different motions. No single tape was qualified across surfaces.

## Fixed choices and direct results

[Reconstruct](../../scripts/continual/spin_range_freeze.py) only the robust solutions from the pilot's second sample split. Reuse the serialized common tape index and the opening and two continuations. For late and separate solutions only scores were saved. Recover their indices with the same scores on the old six cases and first row-major maximum per sign, checking the full pilot score dictionary exactly. Freeze before broader [replay](../../scripts/continual/spin_range.py). Without a robust solution or split keep the original motion. No tuning on these outcomes. The offer-specific choices use hindsight. The separate and late solutions receive the correct sign before launch and at the split respectively. Active has a shared edited opening followed by the correct sign branch. At zero x require both branches to pass.

Use the original x speed and its reverse, keeping other components. Pilot adds ±1 around each sign. Fast expands this to offsets −5 through +5 in steps of 1. Gentle uses absolute x speeds of 1 and 5 in both directions. Test zero x and all rotation removed separately. Broad requires all 28 cases. Cells count offers earning the second hit **on every case in the column**, with lift above 50 mm/s and rise at least 45 mm. The final two columns require at least 5 mm clearance as well. Each counterfactual keeps every earlier experience as recorded.

| Panel and choice | Witnesses used | Pilot | Fast | Gentle | Zero x | Zero vector | Broad | Broad ≥5 mm | Delayed ≥5 mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Table setup, original / 8 | — | 0 | 0 | 7 | 7 | 7 | 0 | 0 | 0 |
| Table setup, common / 8 | 1 | 1 | 0 | 7 | 7 | 7 | 0 | 0 | 0 |
| Original surface, original / 32 | — | 4 | 2 | 20 | 21 | 21 | 2 | 2 | 0 |
| Common | 8 | 8 | 4 | 20 | 21 | 21 | 4 | 4 | 0 |
| Active | 8 | 8 | 3 | 15 | 17 | 17 | 2 | 2 | 1 |
| Late | 5 | 5 | 4 | 20 | 21 | 21 | 4 | 3 | 0 |
| Separate | 8 | 8 | 2 | 14 | 15 | 15 | 0 | 0 | 0 |
| Livelier, original / 32 | — | 3 | 1 | 29 | 31 | 31 | 1 | 1 | 1 |
| Common | 9 | 9 | 2 | 29 | 31 | 31 | 2 | 2 | 2 |
| Active | 10 | 10 | 4 | 25 | 27 | 27 | 2 | 2 | 2 |
| Late | 7 | 7 | 2 | 29 | 31 | 31 | 2 | 1 | 1 |
| Separate | 10 | 10 | 4 | 22 | 24 | 24 | 2 | 1 | 1 |

Table active and separate each had one witness with the same counts as common. Late used none. One offer in each panel lacked a split. All remain in the denominators. On the two 32-offer panels, common gained two and one broad seconds respectively without displacement. All three gains were on later offers. No option sustained a powered third throughout the broad set. Common lost two and one later powered hits in the gentle set, reducing sums of worst consecutive counts from 22 to 20 and 34 to 33.

On the eight and nine selected common offers, modeled turns summed to 52 vs 86 and 92 vs 145. Median speed was 14.73 vs 17.07 and 16.65 vs 18.26°/s. Median modeled jerk per speed increased to 621 vs 548 and 552 vs 498. [CL1494](../cl1494_motion_alternative/README.md) supplies the five-axis 30 Hz command and response metrics. Nominal command replay was exact and maximum modeled position error below 2 × 10⁻¹⁴°. These are simulations. Speeds differ and greater smoothness at equal speed is unproven.

## Which range matters?

After seeing those results, [fill intervening speeds](../../scripts/continual/spin_range_grid.py) at every integer x spin from −40 through +40 rad/s, with other spin unchanged. The table common motion on 142028 raised the largest centered interval retaining a powered second and 5 mm margin from ±16 to ±23 rad/s. Delaying the edited motion lost this criterion even at zero x. The other three first table tapes reached ±16, ±17 and ±15. On the livelier sixth offer 142033 the interval improved from ±17 to ±25 with or without the delay. Across the livelier panel only 7/32 common tapes covered ±25 and none covered ±30. These discrete tests cannot certify a continuous interval.

Prefer a common opening on gentle drops. To justify sign-specific responses, first show the camera can distinguish both **direction and magnitude** before irreversible motion on the relevant drop. [CL1492](../cl1492_rotation_optics/README.md) found intermittent sign information in synthetic marked images. Here even perfect sign routing through the previously selected motions sacrificed gentle seconds. The pilot tapes share seeds across panels and use recorded future commands and stop times. Delay holds the prior pitch target at the second sample split, shifts remaining pitch commands by one read and truncates at expiry. The fixed optical availability may be inaccurate after a movement edit. No deployment, spin estimation, acquisition, retention or safety result follows.

## Reproduce

Use a disposable checkout without the generated trials file. The first command verifies the stored menu. Generation refuses to overwrite the trials file. Summary replay alone uses the saved trials.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.spin_range_freeze | cmp - artifacts/cl1499_spin_range/witnesses.json
.venv/bin/python -m scripts.continual.spin_range | cmp - artifacts/cl1499_spin_range/results.json
.venv/bin/python -m scripts.continual.spin_range_grid | cmp - artifacts/cl1499_spin_range/grid.json
.venv/bin/python -m scripts.continual.spin_range replay | cmp - artifacts/cl1499_spin_range/results.json
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_spin_range.py
```

Five tests passed. All trial records matched after regeneration. The menu, summary and grid reproduced byte for byte. CPU time was 10.92 s for the fixed menu, 7.52 s for replay and scoring, 8.54 s for the grid, 20.23 s for menu, summary and trial verification, 12.69 s for grid verification and 3.68 s for tests. Total 63.58 CPU s excluding exploratory inspection.
