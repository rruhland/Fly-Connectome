# CL2067 · Does the simulated paddle move like the one in the camera?

[Download the offline reader](ready-flex.pyz). It compares the recorded side view with the blade motion implied by the encoders. A prior drop can help distinguish a delayed camera from a paddle that keeps moving after the joints settle. The program reads existing numeric Ready copies. It has no arm, camera, network or launcher interface and saves no files.

**Use this to choose simulations to check.** On eight simulated installations, the first usable drop reduced error on all 46 later movements relative to a rigid paddle with learned delay. It narrowed the eight historical alternatives to a median of three per installation, retaining the original in all eight. When we used actual joint readings and timing with *synthetic*, noisy blade marks, every history remained ambiguous. Real performance is unknown. No result authorizes motion, certifies a stop or verifies a bounce.

## Try it locally

Place just the program in a private folder and open a terminal there. Use Python 3.10 or newer. On Windows run the following command. On Linux or macOS replace `py -3` with `python3`.

```powershell
py -3 -I -S -B ready-flex.pyz demo
```

The demo has seven simulated activations and one wait. On the second movement, the model learned from the first has 0.38 apparent mm error vs 0.74 with learned rigid timing. In this example four response types still fit. On 41 of 203 intervals with a retained target, the shoulder encoder moved at least half a nominal count.

For the synthetic file example, put [001.json](../cl1952_field_receipts/example/001.json), [002.json](../cl1952_field_receipts/example/002.json) and [003.json](../cl1952_field_receipts/example/003.json) in the folder.

```powershell
py -3 -I -S -B ready-flex.pyz review 001.json 002.json 003.json
py -3 -I -S -B ready-flex.pyz review 001.json 002.json 003.json --json
```

For a local comparison, substitute simple filenames of **copies** from one existing uninterrupted [strict Ready v3](../cl1952_field_receipts/README.md) session, in order, with unchanged mounting. Use the non-demo native desk PAN, desk1, pause2 and react1 records. Use letters, digits, dots, hyphens and underscores, without paths or links. Never mix synthetic and unflagged files. Keep records and results private. Each run starts fresh, so supply all preceding records again. The tool checks receipt integrity and ordering but cannot authenticate the equipment or verify a stable mounting. The third example has a useful prefix but an interruption prevents learning.

* Compare **Carry** with **Tuned lag** on records after the first update. Both use the current measured arm. Only Carry allows the blade to flex. For proposals use [CL2018](../cl2018_ready_edge/README.md), and for the earlier link between commands and joint movement use [CL2008](../cl2008_ready_mirror/README.md).
* **Ambiguous** means several response types fit. **Single candidate** leaves one type in this small library. Its timing can still be uncertain. **Outside library** means the best average discrepancy exceeds 2 apparent mm. **No usable movement** means there was no qualifying record. Skipped rows leave earlier evidence unchanged.
* The [CL2048](../cl2048_desk_fit/README.md) numbers indicate which existing simulation cases share an accepted response and age within 5 ms. Keep alternatives when they disagree. The same response can coexist with different tilt, spin and rebound. An empty list means no matching pair. Do not adjust a physical setting from these numbers.

## What was actually measured

In [the pinned camera loop](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/cameras.py#L212-L230), the clock is sampled after the host read returns. Exposure age is unknown. [Ready](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready_views.py#L374-L406) detects the edge-grip blade on each side image and [registers](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_scene.py#L124-L131) its center against the background. [Desk](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/desk.py#L170-L217) and [Attempt](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/attempt.py#L333-L368) pass this mark and host stamp to [the v3 writer](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/practice.py#L154-L161). Thus `marks[i][0]` is a detected position paired with `samples[i].stamp`. The separate `survey.blade` is the stationary reference. Missing detections stay missing.

Convert the visible vertical shift using a nominal 76 mm blade radius. Use the CL1307 local vertical tangent on the three pitch axes, relative to the first active reading. Integrate each [CL2061 response](../cl2061_flex_read/README.md) and rigid over five shutter samples spanning 26 ms with linear interpolation on real read intervals. Start comparison at +93 ms so all tested ages have support. Each measured trajectory extends only through the read that consumed the image. This reconstructs motion already observed. It does not predict a future joint movement from a command.

Average absolute error within each completed movement, then weight movements equally. Require eight marks, 5 mm modeled pitch travel and 2 apparent mm visible span. Keep hypotheses within .5 apparent mm of the best. The bounds are engineering tolerances. Full JSON includes the accepted ages and aligned scale lists. Quiet-pair checks require consecutive visible marks 20–65 ms apart and unchanged references and readings within half a count on each interval spanning all modeled exposure windows. Motion between measurements is unresolved.

## Evidence from previously seen simulation

Repackage the [CL2049](../cl2049_desk_stress/README.md) carry observations and issued changes, using synthetic exchange metadata as in CL1972. Of 64 offers, ten waits and 54 updates. Of 2,779 supported frame times, four lacked detections. Report mean absolute error in apparent mm before each update. Frozen averages the four flexible prototypes at 40 ms. Exchanged learns from setup i+4 modulo 8. Neither has access to future offers.

| Usable movements | Fixed rigid | Tuned rigid | Frozen | First update only | Carry | Exchanged |
|---|---:|---:|---:|---:|---:|---:|
| First, 8 | 1.197 | 1.197 | .937 | .937 | .937 | .937 |
| Next five per setup, 40 | 1.166 | .951 | .891 | .301 | .301 | 1.303 |
| Remaining 6 | 1.082 | .846 | .875 | .305 | .305 | 1.164 |
| All 46 later | 1.155 | .937 | .889 | .301 | .301 | 1.285 |

Carry improved 46 and displaced zero vs each comparator except first-only, which tied every time. The smallest advantage over tuned rigid after omitting one setup was .600 apparent mm. Five of eight final histories had a single response type. The exact response and age overlap retained 19 of 64 historical alternatives across setups. The 5 ms tolerance retained 25, ranging from one to seven per setup. The generating response and nominal age remained in every updated set. This library contains the actual generated prototypes.

Retained commands still preceded measured movement on 303 shoulder, 169 elbow and 92 wrist-flex intervals out of 1,512. Pan and roll stayed still. Two of 865 fully bracketed quiet pairs showed ≥1 apparent mm of vertical change. Quiet late frames were common in the 1.97 s simulations. In the [exploratory +600 ms check](SHORT.md), no quiet pairs qualified. With one fifth of marks randomly dropped and .65 apparent mm Gaussian noise, error was .560 carried vs .634 after the first lesson alone and 1.226 for tuned rigid. Nine improved and none worsened vs first-only. One noisy replay cannot establish a lasting benefit.

## Where identification fails

The [published R8 traces](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) include read and frame times, encoder motion, derived lift and blade visibility. Separate face centers are absent. Use those clocks and derived lift to generate **synthetic** vertical marks independently at 47 ms age. Preserve missing detections and skip updates on interrupted 55 and 58. With clean synthetic observations, two of five in-library responses resolved to one type. Adding ±6 ms uniform age jitter and .65 apparent mm noise left all five ambiguous. The true response remained in each. An intermediate tool outside the library looked closest to D. Adding a 12 apparent mm registration offset after three records caused every final fit to fall outside the library. Missing or stuck marks yielded no update.

A smaller correlated image error can be invisible to this check. Across 167 R8 frame times a constructed registration error averaging .884 apparent mm in magnitude and peaking at 2.46 would make D appear exactly rigid. This is a counterexample, with no estimate of actual registration error. Real conclusions require independently synchronized evidence.

## Reproduction

[Protocol](PROTOCOL.md) · [Summary and pinned inputs](summary.json) · [Per-offer results](records.json) · [Clock stress](stress.json) · [Reader](../../scripts/continual/ready_flex67.py) · [Builder](../../scripts/continual/ready_flex67_build.py) · [Tests](../../tests/test_ready_flex67.py)

From the research checkout with the pinned Git object, these commands check the archive and reports byte for byte. To regenerate missing outputs in a separate clean checkout append `--record` to the builder. It refuses differing existing files.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 4 .venv/bin/python -m scripts.continual.ready_flex67_build
taskset -c 4 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_ready_flex67.py
sha256sum --check artifacts/cl2067_ready_flex/files.sha256
```

13 tests passed on Linux. Final build and byte verification took 5.062 and 4.010 parent CPU seconds, excluding child processes, tests and development. A preliminary exact comparison of floating-point prototype constants stopped at .22000000000000003 vs .22. Verification uses absolute tolerance below 10⁻¹⁵ for those constants. No private recordings, Windows run, physical movement or new player tested.
