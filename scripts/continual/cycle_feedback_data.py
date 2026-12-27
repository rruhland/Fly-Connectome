"""CL1801. Pinned development histories and mechanical checks, outside the readout."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import cycle_feedback as motor, cycle_reserve as records
from . import paired_departure_score as engine
from .paired_departure_score import common, fit, cpu, old

ROOT = Path("artifacts/cl1801_cycle_feedback")
HELD = Path("artifacts/cl1770_bounce_alternative")
FIRST = (1765, 1774, 1771)


def inputs():
    return {ROOT/"PROTOCOL.md", Path(__file__), Path(records.__file__), Path(motor.__file__),
            *engine.run.sources(), *old.inputs(), *(Path(m.__file__) for m in
            (engine, old, old.audit, common, fit, fit.motor, fit.prior, fit.timing,
             common.base.motion, common.base.films.film)), fit.FIT}


def pins(files):
    return {str(f.relative_to(Path.cwd()) if f.is_absolute() else f): sha256(f.read_bytes()).hexdigest()
            for f in sorted(set(map(Path, files)))}


def write(name, data, files):
    result = dict(**data, pins=pins(files), cpu=cpu())
    raw = json.dumps(result, allow_nan=False, default=lambda v: v.tolist()).encode()
    with (ROOT/name).open("xb") as stream:
        stream.write(gzip.compress(raw, mtime=0) if name.endswith(".gz") else raw+b"\n")


def loader(root, files):
    lock = root/"files.sha256"
    files.add(lock)
    manifest = {Path(path): h for h, path in (s.split(maxsplit=1) for s in lock.read_text().splitlines())}

    def read(path):
        files.add(path)
        data = path.read_bytes()
        if sha256(data).hexdigest() != manifest[path]:
            raise ValueError(f"Modified source {path}")
        return json.loads(gzip.decompress(data))

    return read


def examples(panel, files):
    if panel == 1771:
        root = engine.ROOT
        read = loader(root, files)
        for start in range(0, 16, 4):
            for c in read(root/f"check-{start}.json.gz")["cases"]:
                for item in c["rows"]:
                    r, = read(root/item["sign"]/f"prior-{c['index']}.json.gz")
                    yield item["film"], r, None
    elif panel == 1770:
        read = loader(HELD, files)
        for start in range(0, 44, 4):
            for item in read(HELD/f"verify-{start}-{start+4}.json.gz")["rows"]:
                g, i = divmod(item["seed"]-177001, 22)
                r, = read(HELD/f"arm-{g}"/f"prior-{i}.json.gz")
                if item["level"] is None:
                    assert not any(t["started"] or t.get("rateReadout") for t in r["trace"])
                    yield None, r, None
                    continue
                f = engine.films.film(item["group"], np.array(item["params"]), r, "prior", engine.archive.sim)
                yield f, r, item["prior"]["clock"]
    else:
        for previous, r in records.panel(panel, files):
            yield previous["film"], r, previous["phases"]


def prepare(panel, f, row):
    p = np.asarray(f["params"], float)
    e = engine.train.films.film.example(f, row, "recent", engine.BASE)
    state = old.audit.initial(row)["table"]
    clock, crossed = motor.phase(e["frames"])
    fixed, _ = motor.phase(e["frames"], False)
    e.update(panel=panel, p=[p], setup=fit.law.calibration("constant", p[109], 2., 0.),
             phase=clock, fixed=fixed, cross=crossed, state=state, x0=fit.baseline(e))
    return e


def verify(e, row, play, sim):
    p, = e["p"]
    u, detail = play(p, e, e["x0"][None], e["state"][None].copy(), detail=True)
    np.testing.assert_array_equal(u[0], e["tape"])
    q = np.array([r["measured"][1:4] for r in row["trace"][16:]])
    np.testing.assert_allclose(detail[0, :, :3], q, atol=1.e-8, rtol=0.)
    common.validate(e, u)
    h = sim(p, u, e["setup"])[0]
    np.testing.assert_allclose(h[h[:, 3] > 0, :5], np.array(e["r"]["expected"]).reshape(-1, 5),
                               atol=1.e-7, rtol=0.)
    assert motor.heights(h, e["deadline"]) == records.powered(
        [c for c in row["contacts"][1:] if c["time"] < e["deadline"]], speed=-np.inf)
    return detail[0]
