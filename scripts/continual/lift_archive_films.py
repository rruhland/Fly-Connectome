"""CL1759. Verify and preserve the two disjoint historical film panels."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from . import lift_archive_rule as rule
from . import lift_archive_screen as screen
from .lift_archive_rule import fit

LOCK = "3423ef11cdfb14a007ee105eaf105cfcc4def95284b324a51ed2a629b2a9d77f"
OUT = fit.ROOT/"extra_films.json.gz"


def main():
    from . import readiness_margin as replay, plant_switch as plant
    from . import strike_lookup as study
    cpu = study.base.run.audit.archive.cpu_time
    assert sha256(Path(rule.__file__).read_bytes()).hexdigest() == LOCK
    earlier = {r["seed"] for r in screen.read(fit.SOURCE)["rows"]}
    files = [Path(__file__), Path(rule.__file__), fit.FIT, fit.SOURCE, replay.JS,
             replay.sim.CPP, replay.sim.FIT, replay.sim.base.SCRIPT, replay.fork.CONTACT,
             replay.sim.CPP.with_suffix(".cjs"), plant.JS, *(Path(m.__file__) for m in
             (plant, plant.prev, replay, replay.timing, replay.sim, replay.fork,
              replay.timing.ref, replay.timing.ref.body, replay.sim.base, replay.score))]
    rows = []
    for panel, source in ((1705, plant.prev), (1709, plant)):
        with (patch.object(replay, "roster", source), patch.dict(replay.MODES, {"prior": source}),
              patch.object(replay.timing, "play", source)):
            for g in range(4):
                path = source.path(g, "prior")
                cost = source.ROOT/f"cost-prior-{g}.json"
                files.extend([path, cost])
                films = replay.capture(g, "prior") if panel == 1709 else replay.timing.capture(g, "prior")
                for film, z in zip(films, screen.read(path)[:-1], strict=True):
                    assert film["seed"] == z["seed"] and z["seed"] not in earlier
                    rows.append(dict(panel=panel, path=str(path), film=film))
                print(panel, g, cpu(), flush=True)
    assert len(rows) == len({r["film"]["seed"] for r in rows}) == 48
    fit.write(OUT, dict(rows=rows, cpu=cpu(), pins=study.base.src.pins(files)))


if __name__ == "__main__":
    main()
