"""Re-emit real archived TT42-format point prefixes without re-playing any point."""

import argparse
import gzip
from pathlib import Path
import re
from resource import RUSAGE_SELF, getrusage
from sys import getsizeof
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

from .tt4_transfer_trial import _hash, _read, _write
from .tt109_course_gzip import CourseGzip


def checkpoint_sha(snapshot):
    # Only the metadata trailer is needed. Do not create a second parsed
    # copy of the season just to read a field after the large rows array.
    tail = b""
    with gzip.open(snapshot, "rb") as stream:
        while data := stream.read(262144):
            tail = (tail + data)[-8192:]
    match = re.search(rb'"checkpoint_sha256":"([a-f0-9]{64})"', tail)
    return match[1].decode() if match else None


def measure(source, target, mode, limit, resume=0, sample_step=1):
    if not 0 <= resume < limit or sample_step < 1:
        raise ValueError("At least one point after the initial prefix is required")
    if sample_step > 1 and mode != "legacy":
        raise ValueError("Sample only the stateless legacy writer")
    original = _read(source)
    document = {k: v for k, v in original.items() if k not in ("temporal", "risk", "schedule")}
    rows = document["rows"]
    if resume >= len(rows):
        raise ValueError("The archive has no point after the initial prefix")
    document["rows"] = rows[:resume]
    actual_metadata = {}
    for i in range(12, min(len(rows), limit) + 1, 12):
        if i <= resume:
            continue
        snapshot = source.with_name(f"{source.name.split('.')[0]}-{i:02}.json.gz")
        if snapshot.exists():
            actual_metadata[i] = checkpoint_sha(snapshot)
    allocated = getrusage(RUSAGE_SELF).ru_maxrss
    fast = CourseGzip() if mode == "incremental" else None
    observations = []
    with TemporaryDirectory(prefix="tt109-") as work:
        path = Path(work) / "course.json.gz"
        for i, row in enumerate(rows[resume:limit], resume + 1):
            document["rows"].append(row)
            if sample_step > 1 and i not in (resume + 1, min(len(rows), limit)) and i % 12 and i % sample_step:
                continue
            # Real saved NPZ digest for available twelve-point twin files. At
            # intermediate steps use the taped motor SHA of the real point.
            document["checkpoint_sha256"] = actual_metadata.get(i) or row["memory"]["after"]
            tick, start = perf_counter(), process_time()
            closed = fast.write(path, document) if fast else _write(path, document)
            main_cpu, main_wall = process_time() - start, perf_counter() - tick
            snapshot_cpu = snapshot_wall = 0.
            if i % 12 == 0:
                snap = path.with_name(f"course-{i:02}.json.gz")
                tick, start = perf_counter(), process_time()
                if fast:
                    fast.snapshot(snap, closed)
                else:
                    _write(snap, document)
                snapshot_cpu, snapshot_wall = process_time() - start, perf_counter() - tick
                assert _hash(path) == _hash(snap)
            observations.append(dict(points=i, gzip_sha256=_hash(path), bytes=path.stat().st_size,
                  main_cpu_s=main_cpu, snapshot_cpu_s=snapshot_cpu, main_wall_s=main_wall,
                  snapshot_wall_s=snapshot_wall))
            if i in (12,24,48,64,96,128):
                print(mode, i, round(sum(r["main_cpu_s"] + r["snapshot_cpu_s"] for r in observations), 3), flush=True)
        result = dict(mode=mode, source=str(source), source_sha256=_hash(source), points=len(observations),
                      observed_play_cpu_s=sum(row.get("runtime_cpu_s", 0) for row in rows[resume:limit]),
                      peak_rss_setup_kib=allocated, peak_rss_total_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                      retained_deflated_capacity_bytes=getsizeof(fast.compressed) if fast else 0,
                      last_finalizer_bytes=len(closed) if fast else 0, prefixes=observations)
        if resume:
            result["resumed_immutable_rows"] = resume
        if sample_step > 1:
            result.update(sample_step=sample_step, final_point=min(len(rows), limit))
    _write(target, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("legacy", "incremental"))
    p.add_argument("--source", type=Path, default=Path("artifacts/tt46_season/learning.json.gz"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--resume-prefix", type=int, default=0)
    p.add_argument("--sample-step", type=int, default=1, help="sample this stride plus all twin checkpoints")
    a = p.parse_args()
    measure(a.source, a.out, a.mode, a.n, a.resume_prefix, a.sample_step)
