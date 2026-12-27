"""CL1856. Compare learned rates at equal optical information."""
from pathlib import Path

import numpy as np

from . import pair_survival as study
from .travel_rate_score import films, pair, src, action, SIZE, memory, aggregate

ROOT = study.ROOT


def main():
    path = ROOT/"fit.json.gz"
    data = pair.read(path)
    assert src.pins(list(map(Path, data["pins"])))==data["pins"]
    assert any(b["log"][-1]["best"][1]>78 and b["log"][-1]["best"][3]>5
               and np.any(b["w"]) for b in data["models"].values())
    reference = study.previous.ROOT/"results.json.gz"
    prior = pair.read(reference)
    files = [path, reference, Path(__file__), Path(study.__file__), *map(Path, prior["pins"])]
    assert src.pins(list(map(Path, prior["pins"])))==prior["pins"]
    result = {}
    with pair.runtime() as (play, sim):
        for role, fit in data["models"].items():
            w = np.asarray(fit["w"])
            panels = {}
            for name, (count, width) in SIZE.items():
                params, _ = films.records(name, files)
                rows = []
                for i, d in enumerate(params):
                    if i%width==0:
                        bank = memory.Memory([])
                    r = action.read(name, i, files)
                    e = films.build(name, i, r, d)
                    new = study.screen.play_one(play, sim, r, e, w, bank)
                    old = prior["panels"][name]["rows"][i]
                    assert new["seed"]==old["seed"] and new["choice"][:5]==old["choice"][:5]
                    np.testing.assert_array_equal(new["counts"][:, 0], np.asarray(old["counts"])[:, 0])
                    rows.append(new)
                assert len(rows)==count*width
                panels[name] = dict(rows=rows, total=aggregate(rows))
            result[role] = dict(panels=panels, total=aggregate([r for p in panels.values() for r in p["rows"]]))
    study.base.write(ROOT/"results.json.gz", dict(models=result, pins=src.pins(files), cpu=pair.cpu()))


if __name__=="__main__":
    main()
