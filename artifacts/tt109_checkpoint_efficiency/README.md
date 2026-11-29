# Single-stream course checkpoints

The ordinary TT42 runner now serializes each completed game row once. It keeps the suspended gzip deflater and the bytes already emitted. To publish a checkpoint, it clones the deflater, appends the current metadata after the row list, and finishes one independently readable gzip member. Already compressed data and the short tail are written to a temporary file and atomically replaced. Each twelve-point twin reuses the same sealed bytes, and its NumPy bank snapshot remains unchanged.

The JSON order, separators, ASCII escaping, trailing newline, level-9 compression, mutable checkpoint digest, and existing reader are preserved. Resuming from an old checkpoint simply recompresses its existing rows once, with no sidecar. A changed metadata prefix rebuilds the cache. The runner uses this path only for the ordinary immutable row producer and the ordinary gzip writer. Custom play wrappers, writers that decorate or modify a checkpoint, plain JSON paths and `--legacy-checkpoints` use the previous path. Current runs were not restarted.

## Offline measurement

Re-emit the actual ordered native rows from the completed 128-point TT46 season. The incremental path measures all 128 main writes plus ten periodic twin writes. The legacy sample measures the first and last writes, every sixteenth point, and all ten periodic twins with their corresponding main writes. Estimate intervening legacy main-write times by linear interpolation. This does not replay physics, write new NumPy banks, or alter a source artifact. Available real snapshot digest fields are restored at their twelve-point boundaries. Between them the actual row's equally sized motor digest stands in for the unavailable intermediate checkpoint digest. Results use process CPU and accumulated wall time within the timed writes, excluding source reads, bookkeeping hashes and setup.

| Actual TT46 archive replay | Legacy | Incremental |
| --- | ---: | ---: |
| 128-point JSON writer CPU | 93.24 s estimated from 27 timed writes | 1.46 s measured across all 138 writes |
| Main write at point 128 | 1.176 s CPU | 0.012 s CPU |
| First main write after restoring 127 rows | 1.182 s CPU | 1.367 s CPU |
| Peak RSS, cold final-prefix probe | 133.8 MiB | 119.8 MiB |

All 17 compared main gzip files matched byte-for-byte, and every twin matched its main archive. The independently cold resumed point 128 matched the warmed incremental and ordinary gzip SHA-256. The full incremental pass used 1.85 s of measured write wall time under this machine's concurrent load. The legacy sample used 18.27 s CPU and 26.59 s wall time. A separate earlier unthrottled full legacy pass reached point 96 in 61.86 s CPU, versus 55.88 s estimated for those same prefixes by this sample. Treat the 128-point projection as approximate. The archived native play itself used 2,367 CPU seconds, so this projects about 92 CPU seconds saved, or 3.7% of play plus JSON writer time. NPZ saving and untimed overhead are excluded from that projection. [Legacy sampled writes](legacy-sampled.json) · [All incremental writes](incremental.json)

The incremental writer retained a 4.02 MiB compressed buffer at point 128, with a 26.7 kB finalizer. The cold restart rebuilds the prefix once and needs no new on-disk format. The JSON atomic replace does not add a transaction across the existing JSON and NPZ files. Both paths still wrote or would write about 318 MB in checkpoint gzip bytes across the course. [Legacy cold restart](legacy-resume.json) · [Incremental cold restart](incremental-resume.json)

Eight targeted tests passed. They cover exact JSON bytes and key order, `gzip.open` / the standard course reader, single-member zlib EOF, changing metadata, a simulated interruption before replace, and an ordinary TT42 runner replay of recorded native rows that resumes a legacy 12-point JSON/NPZ pair without changing the twin. No native course was restarted.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.experimental.tt109_checkpoint_benchmark legacy --sample-step 16 --out /tmp/tt109-legacy-sampled.json
python -m scripts.experimental.tt109_checkpoint_benchmark incremental --out /tmp/tt109-incremental.json
python -m scripts.experimental.tt109_checkpoint_benchmark legacy --resume-prefix 127 --out /tmp/tt109-resume-legacy.json
python -m scripts.experimental.tt109_checkpoint_benchmark incremental --resume-prefix 127 --out /tmp/tt109-resume-incremental.json
```

The change removes repeated JSON serialization and gzip compression. It does not change the quadratic bytes written over a season because every checkpoint remains standalone. It also does not change controller, camera, opponent, physics, score, or any motor checkpoint content.
