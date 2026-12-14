# CL025 · More room to swing on a lower stand

[Protocol](PROTOCOL.md) · [Geometry](../../scripts/continual/mount_window.py) · [Checks](../../scripts/continual/mount_report.py) · [Results](results.json)

A sampled interior contact meeting approximate drive and speed requirements with 0.04 rad spare shoulder and elbow travel was much easier to find with a lower base. Each cell counts arrivals with a witness among the same 524,288 postures. Replayed native ball paths stop at the same endline cutoff. The standard mount matches TT2362 on the first 14.

| Base change | Early speed | Early with spare travel | Later speed | Later with spare travel |
|---|---:|---:|---:|---:|
| None | 9/14 | 4/14 | 9/20 | 5/20 |
| 60 mm down | 14 | 14 | 20 | 20 |
| 110 mm back | 11 | 9 | 16 | 12 |
| Both | 14 | 14 | 20 | 20 |

Lowering alone would place the fixture inside the table. Test the combined change in loaded dynamics as a separate body benchmark. The approximate screen missed both early and two of three later stable CL024 returns on the original mount. Never use its negative result to label an arrival impossible. It estimates access to a particular kind of face contact, without modeling execution. No mount has been validated for construction.

Run the following from the repository root with the project environment. The original screen took 86.57 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
python -m scripts.continual.mount_window
python -m scripts.continual.mount_report
```
