# TT182 ordinary-wide optical cost

TT182 uses the original fixed 384×288 eye images at 30 simulated Hz and the original 60 Hz joint-control clock. It does not change the camera projection, the plant, the ordinary actor or the continuously randomized physical opponent. It is separate from the 120 Hz crop work.

## Why a causal scissor did not qualify

The ordinary detector has two consumers per eye. The tracker scores components with its own causal prediction. The learned rebound/flight adapter independently scores them without that prediction. Both need all 8-connected chroma components on the original pixel grid, absolute centers, counts, areas and original image-edge clipping. A valid-looking component in a prior-RGB rectangle cannot rule out a better component outside it. Registration, wrist sensing and arbitrary RGB users are outside the scope of the new adapter.

MuJoCo itself also overwrites incoming OpenGL scissor state. Setting an explicit 17×19 scissor immediately before each of three real draws did not constrain it. After `mjr_render`, scissor was disabled, the box was the full 768×288 viewport, and both images were byte-identical to the unrestricted stock draw. The public source shows the full scissor being set for clearing and then disabled before eye rasterization. Merely changing the MuJoCo viewport would change sampling, which was already rejected in TT54 and TT91. [MuJoCo raster source](https://github.com/google-deepmind/mujoco/blob/3.4.0/src/render/render_gl3.c#L942-L951)

Wide direct full-scene raster with one color read was also tested. On 141 actual pairs it took 5.729 CPU seconds versus 2.874 for stock. Twelve RGB bytes differed across two eye images, causing one ordinary unpredicted detection difference in the 282 eyes. Neither route was adopted. `initial-probe.json` holds that inspection.

## Exact alternative at the detector boundary

The already packed TT54 wide renderer makes a real full-projection dynamic RGB raster and composites the cached static color at the same location under a strict native depth comparison. A pixel can pass the ordinary integer-orange mask only if at least one of those two actual RGB colors passes. Get that union across every pixel in both original views, read the exact 32-bit floating depth only in the two support rectangles, and keep the original depth comparison in those rectangles. Outside them both candidates are already proved non-orange. A broad support falls back to ordinary whole-frame depth, and unknown renderer conditions fall back to the ordinary renderer.

No prior or current simulated location, geometry identity, launch seed, or future frame decides the region. The ordinary actor sees a representation of the same whole-field detector support, not a new source of privileged ball data. Values outside the proven support are zeros. Such a carrier is **not a photograph** and cannot be reused for registration, a changed detector, footage export, or an intensity-based consumer. Both predicted and unpredicted detectors retain the identical full image coordinates, shape, connected regions and ties. The proof distinguishes this from claiming RGB-byte parity everywhere.

TT54 already accelerated packed readback. TT75 and TT91 used a different high-rate crop and proved the importance of unchanged viewports. TT139 coalesced equal-timestamp wide exposures and found an exact dense staging readback was not faster. TT167 showed that accelerating a small body kernel alone did not reliably improve whole play. The archived prefix and prospective full-point gates therefore require actual whole-camera and whole-loop timing, not merely an attractive read count.

## Result

The archived replay of three original ordinary points covered 459 actual controls, 230 real stereo exposures and 460 eyes. Every full-frame integer-orange mask was bit-identical, as was every standard causal pursuit packet, including abstentions. The actual sparse path ran on all 230 exposures. Depth fetches fell from 50,872,320 to 8,599 pixels while the full dynamic color raster and read remained unchanged.

| Measured process CPU | Packed ordinary | Whole-field support |
| --- | ---: | ---: |
| Camera | 4.453 s | 4.315 s |
| Ordinary optical processing | .604 s | .392 s |
| Combined per control | 11.02 ms | 10.25 ms |

The **3.09% camera saving missed the preassigned 12% camera gate**. Even the combined prefix saving of about 0.76 ms per command is only about 3% of the 25.43 ms/control ordinary TT167 point. The gain was inconsistent across the camera prefix pairs and did not justify whole-point timing. No closed-loop or learned-checkpoint parity claim is made for the new adapter, and it is not installed anywhere by default. In the motivating TT167 point, completely eliminating camera CPU would still leave approximately 17.8 ms/command. Reaching 16.67 ms on this host needs progress outside this camera path, particularly the larger near-side native rollout cost.

The timing covers each camera call independently on the same actual physical state. Acquisition order alternates at every exposure. The separate mask audit, extra replay processing and compile are outside the camera timer. CPU is from a shared Mesa software-rendering simulation, not a hardware camera or wall-rate prediction. The protocol and official result are `protocol.json` and `screen.json`.

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
nice -n 5 python -m scripts.experimental.tt182_wide_bench screen
python -m pytest -q tests/test_tt182_sparse_depth.py
```
