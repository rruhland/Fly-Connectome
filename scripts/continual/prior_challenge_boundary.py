"""CL1752. Exploratory control with a zero first tap during Ready."""
from hashlib import sha256
from pathlib import Path
import gzip
import json

import numpy as np

from . import prior_challenge as study
from .prior_challenge import primary, ROOT


LOCK = "9ade0bb90afb5c1f69c60db16a2bd724a5a816a5ce6d3f04fa05be7cd7974f09"


def boundary():
    return np.diag([0.] + [32 * primary.STEP**2 / 7] * 7)


def reissue(source, row, film, old, constants, weights, play, sim):
    bank = study.states(source, row, constants)
    slot = study.ROLES.index("delay")
    u, q = primary.ready(row)
    cov = np.stack([boundary()] * 3)
    mean = bank[study.ROLES.index("generic"), :24].reshape(3, 8)
    bank[slot, :24] = source.train.condition(u, q, mean, cov).ravel()
    result = study.score(source, row, film, bank, weights, play, sim, old["owner"])
    assert result["seed"] == old["seed"]
    assert not bank[slot, :24:8].any()
    for j in range(len(bank)):
        if j != slot:
            np.testing.assert_array_equal(result["pitch"][j], old["pitch"][j])
    return dict(seed=result["seed"], initial=bank[slot, :24],
                mae=result["opening"]["mae"][slot] if result["opening"] else None,
                phases=result["phases"][:, slot], high_phases=result["high_phases"][:, slot],
                **{k: result[k][slot] for k in (
                    "hits", "high", "floor", "strong", "tail", "turns", "issued", "pitch")})


def main():
    from . import table_observer as source, readiness_margin as archive

    plan, anchor = ROOT / "BOUNDARY.md", ROOT / "results.json.gz"
    assert sha256(plan.read_bytes()).hexdigest() == LOCK
    prior = json.loads(gzip.decompress(anchor.read_bytes()))
    files = list(map(Path, prior["pins"]))
    assert source.base.src.pins(files) == prior["pins"]
    files.extend([plan, anchor, Path(__file__)])
    w = np.array(json.loads(source.run.BASE.read_bytes())["models"]["free"]["w"])
    constants = source.learned()
    data = {"cold": [], "table": [], "old": []}
    with source.train.fit.runtime() as (play, sim):
        for b in prior["blocks"]:
            i = b["index"]
            for mode in ("cold", "table"):
                row = study.load(source, i, mode, [])
                film = study.film(i, np.array(b["params"]), row, mode, archive.sim)
                data[mode].append(reissue(source, row, film, b[mode], constants, w, play, sim))
        for _, film, row, _ in primary.streams(source.train, files):
            if not film["offer"]:
                old = prior["old"][len(data["old"])]
                data["old"].append(reissue(source, row, film, old, constants, w, play, sim))
    for mode, rows in data.items():
        print(mode, np.mean([x["mae"][0] for x in rows]), np.mean([x["mae"].mean() for x in rows]),
              *(sum(r[k] for r in rows) for k in ("hits", "high", "floor", "strong", "turns", "issued")))
        refs = prior["old"] if mode == "old" else [b[mode] for b in prior["blocks"]]
        print([(r["seed"], a["hits"][0], a["hits"][6], r["hits"])
               for r, a in zip(rows, refs, strict=True) if r["hits"] not in (a["hits"][0],)
               or r["hits"] != a["hits"][6]])
    payload = json.dumps(dict(rows=data, pins=source.base.src.pins(files)),
                         default=lambda a: a.tolist(), separators=(",", ":"), allow_nan=False)
    with (ROOT / "boundary.json.gz").open("xb") as f:
        f.write(gzip.compress(payload.encode(), mtime=0))


if __name__ == "__main__":
    main()
