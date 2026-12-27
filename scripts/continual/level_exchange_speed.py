"""CL1734. Post hoc accounting for the speed delivered under the ball."""
import gzip
import json
from pathlib import Path
import resource
from unittest.mock import patch

import numpy as np

from . import level_exchange as study

ROOT = study.ROOT
DATA = ROOT / "results.json.gz"
KEYS = ("000", "100", "110", "111")


def probe(code, terms):
    edge = "if(r>.076) return count;"
    slot = "hit[2]=r;"
    assert code.count(edge) == code.count(slot) == 1
    code = code.replace(edge, "if(r>.076 && count==0) return count;")
    if terms:
        # Record the two velocity terms in place of radius and lift.
        code = code.replace("hit[0]=lift;", "hit[0]=dot(next-face,n)/dt;")
        code = code.replace(slot, "hit[2]=-dot(rel,n-n0)/dt;")
    return code


def reissue(row, base, key, simulators, shift):
    sources = [base[actor]["film"] for actor in ("prior", "adapt")]
    a, p, m = map(int, key)
    origin = sources[p]["params"]
    angle = study.pitch(sources[a]["params"][121:124])
    params = study.remount(origin, angle)
    u, clipped = study.translate(sources[m], params[110:115], row["stop"])
    assert clipped == row["data"][key]["clipped"]
    h, terms = [np.stack([sim(shift(params, t), u[None])[0] for t in study.TICKS])
                for sim in simulators]
    np.testing.assert_array_equal(h[:, :, [1, 3, 4]], terms[:, :, [1, 3, 4]])
    np.testing.assert_allclose(h[:, :, 0], terms[:, :, 0] + terms[:, :, 2], atol=1e-12, rtol=0)
    out = []
    for j, b in enumerate(h):
        valid = np.cumprod((b[:, 2] <= .076) & (b[:, 3] > 0)).astype(bool)
        legal = b * valid[:, None]
        if j == 6:
            visible = legal[valid & (b[:, 3] < row["deadline"])]
            np.testing.assert_array_equal(visible, row["data"][key]["contacts"])
        n = row["data"][key]["hits"][0][j]
        assert study.grade.counts(legal, row["deadline"]) == n
        out.append(np.c_[b, terms[j, :, 0], terms[j, :, 2]][:n+2].tolist())
    return out


def evaluate():
    from . import drop_timing as timing, sliding_impact as fork
    x = study.grade.read(DATA)
    assert study.grade.pins(map(Path, x["pins"])) == x["pins"]
    source = study.grade.read(study.SOURCE)
    files = [DATA, ROOT / "SPEED_CHECK.md", Path(__file__)]
    code = fork.source()
    with (patch.object(fork, "source", return_value=probe(code, False)), fork.runtime() as full,
          patch.object(fork, "source", return_value=probe(code, True)), fork.runtime() as terms):
        records = []
        for row, base in zip(x["panels"]["adapt"], source["rows"], strict=True):
            assert row["seed"] == base["seed"]
            data = {key: reissue(row, base, key, (full, terms), timing.desynchronize)
                    for key in KEYS}
            records.append(dict(seed=row["seed"], data=data))
    cpu = sum(r.ru_utime + r.ru_stime for r in map(
        resource.getrusage, (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)))
    return dict(rows=records, pins=study.grade.pins(files), cpu=cpu)


if __name__ == "__main__":
    result = evaluate()
    with (ROOT / "speed.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    print(result["cpu"])
