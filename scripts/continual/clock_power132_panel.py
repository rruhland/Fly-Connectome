"""Public-only CL2130 movement on simulated host-clock series. No actual arm."""
from functools import lru_cache
from pathlib import Path
from time import process_time
import gzip
import json
import sys

import numpy as np

from . import clock_power132 as clock, power_practice130_panel as source
from . import pitch_share127_panel as fresh, pitch_share127_factors as intervention
from . import ready_clock92_panel as earlier

ROOT = Path("artifacts/cl2132_clock_power")
PLAN = ROOT/"PROTOCOL.md"
ROLES = source.ROLES
PANELS = ("ordinary", "higher", "delayed", "latehigh", "paced", "pacedhigh", "legacy", "tilt", "change")
COUNTS = {k: 16 if k == "change" else 8 for k in PANELS}


@lru_cache(maxsize=1)
def materials():
    files = {PLAN, Path(__file__), Path(clock.__file__), Path(source.__file__),
             Path(fresh.__file__), Path(intervention.__file__), Path(earlier.__file__)}
    models, original, params = source.materials(files)
    pinned = dict(files=source.delivery.pins(files), ready=earlier.pins())
    return models, original, params, pinned


def room(name, i):
    if i not in range(COUNTS[name]):
        raise ValueError("unknown room")
    if name == "change":
        p, cam, schedule = fresh.room("fresh", i)
        h = 160 if (i//4) % 2 else 0
        conditions = [dict(law=law, extra_write=.009*late) for law, late in schedule]
        return source.app.source.adjust(p, h), cam, conditions
    high = name in ("higher", "latehigh", "pacedhigh", "tilt")
    p, _, cam, body = source.app.source.source(i, 160 if high else 0)
    if name == "tilt":
        p = intervention.slope(p[None], -p[None, :, 108])[0]
    cfg = dict(tool="legacy" if name == "legacy" else body["tool"],
               law=body["law"], schedule="paced" if name.startswith("paced") else "ready",
               extra_write=.009 if name in ("delayed", "latehigh") else 0.)
    return p, cam, [cfg]*8


def one(p, camera, j, config, player, params):
    fixed, before = player.save()
    actor = player.session(params)
    with source.simulated(player.profile):
        row = clock.play(p, camera, j, actor, profile=player.profile, **config)
    if not row["eligible"]:
        player.filter.restore(before)
    confirm, after = player.save()
    assert fixed == confirm
    if player.filter.mode in ("frozen", "reset") or not row["eligible"]:
        assert before == after
    return row, dict(before=before, after=after, cue=actor.vision.first,
                     errors=actor.drive.errors)


def trial(name, i):
    models, original, params, _ = materials()
    p, camera, config = room(name, i)
    players = {role: source.Skill(role, models, original) for role in ROLES}
    out = []
    for j, x in enumerate(p):
        paths, entries = {}, {}
        for role, skill in players.items():
            row, lesson = one(x, camera(j), j, config[j], skill, params)
            key = row.get("dense_hash", "missing")
            if key in paths:
                assert paths[key] == row
            else:
                paths[key] = row
            entries[role] = dict(index=list(paths).index(key), **lesson)
            assert entries[role]["cue"] == entries["carry"]["cue"]
        if j == 0:
            assert entries["carry"]["index"] == entries["reset"]["index"]
        out.append(dict(roles=entries, paths=list(paths.values())))
    return out


def path(name, i):
    return ROOT/f"{name}-{i}.json.gz"


def main(name):
    _, _, _, pins = materials()
    for i in range(COUNTS[name]):
        t = process_time()
        data = trial(name, i)
        record = dict(pins=pins, name=name, i=i, trials=data, cpu=process_time()-t)
        payload = json.dumps(record, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
        file = path(name, i)
        if file.exists():
            old = json.load(gzip.open(file))
            old["cpu"] = record["cpu"]
            assert old == json.loads(payload), file
        else:
            with file.open("xb") as f:
                f.write(gzip.compress(payload, compresslevel=4, mtime=0))
        print(name, i, round(record["cpu"], 2),
              [sum(a["paths"][a["roles"][role]["index"]]["power"] for a in data)
               for role in ROLES], flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("use assertions")
    for key in sys.argv[1:] or PANELS:
        main(key)
