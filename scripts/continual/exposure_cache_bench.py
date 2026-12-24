"""CL853. Fresh and shared exposure comparison on full CL845/851 records."""
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

from . import exposure_cache as cache, response_controls as panel

ROOT = Path("artifacts/cl853_exposure_cache")
SEED = 84502
ROLES = (*panel.BASE, *panel.EXTRA, "body", "constant", "local", "carry")


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def bench():
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    g = (SEED - 84501) // 4
    panel.run.check_source()
    model = panel.sim.play.desk.residual.fit(panel.sim.play.desk.residual.pairs()[:4], False)
    template = json.loads((panel.ROOT / "donor.json").read_text())["taps"]
    jobs = {args[4]: (args, d) for args, d in panel.study.packets(g) if args[0]["seed"] == SEED}
    jobs.update({args[4]: (args, d) for _, args, d in panel.jobs(g, panel.EXTRA) if args[0]["seed"] == SEED})
    assert set(jobs) == set(ROLES)
    originals = {r["role"]: r for p in (panel.study.path(g), panel.path(g))
                 for r in panel.sim.play.read(p) if r["seed"] == SEED and r["role"] in ROLES}
    expected = [encode(originals[k]) for k in ROLES]
    base = (jobs[k][1] for k in ROLES*2 if k in panel.study.ROLES)
    extras = (jobs[k][1] for k in ROLES*2 if k in panel.EXTRA)
    measurements = {}
    with (panel.study.view(g),
          panel.study.control.calibrated_engine(panel.study.control.SCRIPT, base) as normal,
          panel.study.control.calibrated_engine(panel.SCRIPT, extras) as controls):
        for method in ("fresh", "shared"):
            records = []
            with cache.shared() if method == "shared" else nullcontext() as stats:
                for role, reference in zip(ROLES, expected, strict=True):
                    args, _ = jobs[role]
                    if role in panel.EXTRA:
                        engine, bound = controls, panel.bind(controls, role, template)
                    else:
                        engine, bound = normal, panel.panel.policy(normal, role)
                    before = stats.hits if stats else 0
                    cpu, wall = process_time(), perf_counter()
                    trial = panel.issue(args, bound, engine, model,
                                        originals[role]["trace"][-1]["i"])
                    elapsed, seconds = process_time() - cpu, perf_counter() - wall
                    raw = encode(trial)
                    assert raw == reference, (method, role, "trial differs from pinned run")
                    records.append(dict(role=role, python_cpu=elapsed, wall=seconds,
                                        sha256=sha256(raw).hexdigest(), frames=len(trial["detections"]),
                                        hits=stats.hits-before if stats else 0))
                    print(method, role, round(elapsed, 3), round(seconds, 3), records[-1]["hits"], flush=True)
            measurements[method] = dict(records=records, stats=asdict(stats) if stats else None)
    for key in ("python_cpu", "wall"):
        for v in measurements.values():
            v[key] = sum(r[key] for r in v["records"])
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    inputs = [panel.study.CAL, panel.study.path(g), panel.path(g), panel.ROOT / "donor.json",
              ROOT / "PROTOCOL.md", Path(__file__), Path(cache.__file__)]
    hashes = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in inputs}
    return dict(seed=SEED, measurements=measurements, hashes=hashes, python_cpu=process_time()-start,
                child_cpu=child.ru_utime+child.ru_stime, cv2=cv2.__version__)


if __name__ == "__main__":
    data = bench()
    (ROOT / "results.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    print(data["python_cpu"], data["child_cpu"])
