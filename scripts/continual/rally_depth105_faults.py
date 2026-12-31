"""CL2105. Descriptive fault inventory after launch lock. No change to any controller."""
from pathlib import Path

import numpy as np

from . import rally_serve88_archive as io
from .rally_depth105 import ROOT

OUT = ROOT/"faults.json"
ROLES = ("prior","acquired","online","frozen")


def approach(row, role):
    info = row["roles"][role]
    game = row["records"][info["record"]]
    p = game["points"][-1]
    t = info["role_requests"][0]["tick"]-sum(len(g["obs"]) for g in game["points"][:-1])
    f = info["role_requests"][0]["choice"]["f"]
    hit = p["placements"]["delivered"][0]["near_contact"]
    detail = None
    if hit:
        offset = 1e3*np.subtract(hit["location"],hit["racket"])
        departure = next((e["velocity"] for e in p["events"] if e["kind"]=="separation"
                          and e["collider"]=="learner_racket" and e["time"]>=hit["time"]),None)
        detail = dict(contact_gap_mm=np.linalg.norm(offset), xyz_gap_mm=offset,
                      height=hit["ball"][2], depth=hit["ball"][1],
                      delay_ms=(hit["time"]-t/60)*1e3, velocity=departure)
    reason = next((e["reason"] for e in p["events"] if e["kind"]=="point"),None)
    if not game["win"]:
        assert reason is not None
    return dict(i=row["i"], win=game["win"], reply=game["answered"],
                wide=info["wide"] is not None, risk=info.get("risk"),
                active=info.get("onset") is not None, forecast=f, approach=detail,
                reason=None if game["win"] else reason)


def quantiles(a):
    return np.quantile(a,[.1,.5,.9],axis=0) if a else None


def inventory(rows):
    faults = [r for r in rows if not r["win"]]
    groups = dict(left=lambda f:f[0]<0.,right=lambda f:f[0]>=0.,
                  to_left=lambda f:f[3]<0.,to_right=lambda f:f[3]>=0.,
                  rising=lambda f:f[5]>=0.,descending=lambda f:f[5]<0.)
    exits = [r["approach"]["velocity"] for r in rows if r["approach"] and r["approach"]["velocity"]]
    return dict(faults=faults, touched_on_fault=sum(bool(r["approach"]) for r in faults),
                active=[r for r in rows if r["active"]], wide=sum(r["wide"] for r in rows),
                measured=len(exits), velocity=quantiles(exits), speed=quantiles([np.linalg.norm(v) for v in exits]),
                forecasts=quantiles([r["forecast"] for r in rows]),
                groups={name:dict(n=sum(rule(r["forecast"]) for r in rows),
                                  faults=sum(rule(r["forecast"]) for r in faults)) for name,rule in groups.items()})


def run():
    files = {Path(__file__), Path(io.__file__),Path(io.history.__file__)}
    data = []
    for k in range(12):
        data.extend(io.checked(ROOT/f"game-{k:02d}.json.gz",files)["rows"])
    assert [r["i"] for r in data] == list(range(192))
    values = {role:inventory([approach(r,role) for r in data]) for role in ROLES}
    io.save(OUT,files,roles=values)


if __name__=="__main__":
    run()
