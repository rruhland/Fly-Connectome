"""CL1723. Additional transfer to recorded CL1705 histories."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import opening_effect_score as screen
from .opening_effect_score import actor, fit, source, ROOT


def main():
    from . import delay_readout as base
    sim, timing = base.acquire, base.timing
    files = [ROOT / "fit.json.gz", ROOT / "EXTRA.md", Path(__file__), Path(screen.__file__),
             Path(sim.__file__), Path(timing.ref.__file__), Path(timing.sim.__file__),
             timing.sim.FIT, timing.sim.CPP.with_suffix(".cjs"), Path(base.film.__file__)]
    trained = source.read(files[0])
    assert source.pins(map(Path, trained["pins"])) == trained["pins"]
    constants = sim.learned()
    weights = np.array(json.loads(base.run.BASE.read_bytes())["models"]["free"]["w"])
    rows = []
    with patch.object(timing, "play", sim), base.run.runtime() as play, fit.physics() as impact:
        for g in range(4):
            f = sim.path(g, "prior")
            files.extend([f, sim.ROOT / f"cost-prior-{g}.json"])
            raw = source.read(f)[:-1]
            cases = []
            for j, (r, z) in enumerate(zip(timing.capture(g, "prior"), raw, strict=True)):
                e = base.film.example(r, z, "ready", weights)
                e.update(p=[np.array(r["params"])])
                cases.append(base.case(e, z, None, j, constants))
            rows.extend(screen.evaluate(base, play, impact, trained["model"], "ready", g, -1, cases, raw))
    stats = screen.report(rows)
    assert len(rows) == 24 and stats["prior"]["hits"]["total"] == 40
    output = dict(rows=rows, roles=actor.ROLES, stats=stats, effects=screen.effects(rows),
                  cpu=base.ref.job.cpu(), pins=source.pins(files))
    fit.write("extra.json.gz", output)
    print(output["cpu"])


if __name__ == "__main__":
    main()
