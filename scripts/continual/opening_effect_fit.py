"""CL1723. Reissue the CL1721 opening interventions for simulated practice."""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import opening_effect as actor, repeat_cause as source
from .opening_effect import ROOT, MENU


@contextmanager
def physics():
    from . import sliding_impact as fork
    code = fork.source()
    for old, new in (
        ("if(r>.076) return count;",
         "if(r>.076){ if(count==2) hits[12]=off[1]; return count; }"),
        ("hit[2]=r;", "hit[2]=count==2?v[1]:off[1];"),
    ):
        assert code.count(old) == 1
        code = code.replace(old, new)
    with patch.object(fork, "source", return_value=code), fork.runtime() as sim:
        yield sim


def labels(h):
    vy = np.where(h[:, 1, 3] > 0, h[:, 1, 2], np.nan)
    y = np.where((h[:, 2, 3] > 0) | (h[:, 2, 2] != 0), h[:, 2, 2], np.nan)
    return dict(vy=vy, y=y)


def context(trace, e, signal):
    if not e["frames"]:
        return None
    end = 16 + e["r"]["start"]
    assert trace[end] == e["frames"][0]
    return actor.activation(trace[:end + 1], signal)


def write(name, output):
    with (ROOT / name).open("xb") as f:
        f.write(gzip.compress(json.dumps(output, allow_nan=False).encode(), mtime=0))


def main():
    from . import delay_readout as base
    archive = ROOT.parent / "cl1721_steering_room/results.json.gz"
    data = source.read(archive)
    assert source.pins(map(Path, data["pins"])) == data["pins"]
    assert data["menu"][1:len(MENU)] == [["activation", d, t, m, list(v)] for d, t, m, v in MENU[1:]]
    files = [archive, Path(__file__), Path(actor.__file__), Path(source.__file__), ROOT / "PROTOCOL.md",
             Path(base.__file__), *base.sources()]
    records = data["rows"]
    targets = {k: [] for k in actor.SCALES}
    features = []
    with base.run.runtime() as play, physics() as sim:
        for g, a, cases in base.episodes(files, True):
            if a < 0:
                continue
            raw = source.read(base.films.sim.path(g, "erase"))
            state = base.run.start(1)
            for j, (e, p, x, _, signal) in enumerate(cases):
                r = records[len(features)]
                assert (r["seed"], r["arm"]) == (e["r"]["seed"], a)
                features.append(context(raw[j]["trace"], e, signal))
                batch = np.repeat(state, len(MENU), axis=0)
                u, q = play(p, e, actor.rates(x, range(len(MENU))), batch)
                base.motor.check_commands(e, u)
                state[:] = batch[:1]
                h = sim(p, u)
                checks = dict(hits=source.counts(h, e["deadline"]), high=source.counts(h, e["deadline"], 50),
                              vy=h[:, 1, 2])
                _, checks["turns"], checks["issued"], _ = base.motion.motion(e, q, u)
                for k, value in checks.items():
                    np.testing.assert_allclose(value, r[k][:len(MENU)], atol=1e-10, rtol=0)
                for k, v in labels(h).items():
                    targets[k].append(v)
    assert len(features) == 96
    x = np.array(features)
    y = {k: np.array(v) for k, v in targets.items()}
    model = actor.learn(x, y, actor.reward(records))
    coverage = {k: int(np.isfinite(z).sum()) for k, z in y.items()}
    output = dict(model=model, coverage=coverage, features=x.tolist(), pins=source.pins(files),
                  cpu=base.ref.job.cpu())
    write("fit.json.gz", output)
    print(output["cpu"], coverage, "fixed", model["fixed"])


if __name__ == "__main__":
    main()
