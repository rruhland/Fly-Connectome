"""Is a short, face-normal impulse a trustworthy motor coordinate?"""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt573_expanded_course as source
from . import tt511_departure_action as geometry
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt604_pulse")
PLAN = ROOT/"protocol.json"
A = source.A
DOSE = .38
ROLES = {"stock":0, "plus":1, "minus":-1}


def design():
    cases = _read(source.PLAN)["practice"]
    selected = []
    for width in A.WIDTHS:
        available = [c for c in cases if c["lesson"] == "ordinary" and c["width"] == width]
        selected.extend(sorted(available, key=lambda c:digest_json([604, c["id"]]))[:8])
    files = [Path(__file__).relative_to(Path.cwd()),source.PLAN,geometry.body.BODY,
             geometry.body.actuator.board.MAP, *[source.dest(c,0) for c in selected]]
    plan = dict(cases=selected, amplitude=DOSE, gap=[.04,.24],
                pins={str(f):_hash(f) for f in files},
                gate="At least 12 paired optical observations among 16 ordinary roots, at least 75% "
                     "increase forward velocity by >0.10 m/s under plus versus minus. No amplitude sweep.")
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Pilot changed")
    _write(PLAN,plan)
    print([c["id"] for c in selected])


def normal_axis(ball, center, normal, position_j, normal_j, response):
    """Derivative of decreasing signed gap at fixed observed ball position."""
    sign = 1 if normal[1] >= 0 else -1
    delta = ball-center
    gap = sign*(normal@delta)
    axis = sign*(normal@position_j-delta@normal_j)@response
    return float(gap), axis/max(np.linalg.norm(axis),1.e-9)


class Pulse:
    def __init__(self, direction):
        self.sign = direction
        self.issued = []

    def __call__(self, unused, x, q, ref, stride, lo, hi, u, prev):
        if x is None or x[4] >= -.85 or len(self.issued) >= 4:
            return u
        mapper, response = geometry.body.body()
        gap, axis = normal_axis(np.asarray(x[:3]), *geometry.geometry(mapper,q), response)
        if not .04 <= gap <= .24:
            return u
        send = u.copy()
        send[:5] = A.receipts.rails.limit_signed(u[:5]+self.sign*DOSE*axis,ref[:5],stride[:5],lo[:5],hi[:5])
        self.issued.append(dict(gap=gap, axis=axis.tolist(), applied=(send-u).tolist()))
        return send


def run_case(c):
    start = process_time()
    control = _read(source.dest(c,0))
    s = A.snapshot(c)
    out = dict(id=c["id"],protocol=_hash(PLAN),roles={})
    for role,sign in ROLES.items():
        pulse = Pulse(sign)
        with patch.object(A.skill,"direct",pulse):
            row = A.branch(c,"pulse",None,{"pulse":None},s)
        if not row["scorable"]:
            raise ValueError("Unmatched incoming or unresolved offer")
        if not sign:
            for key in ("actual_suffix","public_suffix","events","placements","target"):
                if digest_json(row[key])!=digest_json(control[key]):
                    raise ValueError(f"Changed stock {c['id']} {key}")
        row["pulse"] = pulse.issued
        row["protocol"] = _hash(PLAN)
        _write(ROOT/f"{c['id']}-{role}.json.gz",row)
        seen = row["public_suffix"][:36]
        optical = A.observed_departure(seen)
        out["roles"][role] = dict(grade=row["target"], velocity=optical, clocks=len(pulse.issued))
    out["cpu_s"] = process_time()-start
    return out


def read_plan():
    p = _read(PLAN)
    if any(_hash(Path(f)) != h for f,h in p["pins"].items()):
        raise ValueError("Source mismatch")
    return p


def run(part):
    p = read_plan()
    A.S.C.worker([2+part])
    for c in p["cases"][part::2]:
        path = ROOT/f"{c['id']}.json"
        if path.exists():
            if _read(path)["protocol"] != _hash(PLAN):
                raise ValueError("Changed trial")
            continue
        with patch.object(A.S.M.C.core,"draw",A.DRAW),A.S.C.NEAR.local.partner.enabled([]):
            result = run_case(c)
        _write(path,result)
        print(c['id'],[r['grade']['legal'] for r in result['roles'].values()],round(result['cpu_s'],2),flush=True)


def report():
    cases = read_plan()["cases"]
    rows = [_read(ROOT/f"{c['id']}.json") for c in cases]
    if not all(z["protocol"]==_hash(PLAN) for z in rows):
        raise ValueError("Protocol mismatch")
    deltas = {}
    for z in rows:
        a,b = (z["roles"][k]["velocity"] for k in ("plus","minus"))
        if a is not None and b is not None:
            deltas[str(z["id"])] = (np.array(a)-b).tolist()
    stronger = sum(d[1]>.1 for d in deltas.values())
    scores = {}
    for role in ROLES:
        grades = [z["roles"][role]["grade"] for z in rows]
        scores[role] = dict(legal=sum(g["legal"] for g in grades),
                            answered=sum(g["powered"] for g in grades),
                            gains=sum(g["legal"] and not z["roles"]["stock"]["grade"]["legal"] for z,g in zip(rows,grades)),
                            losses=sum(not g["legal"] and z["roles"]["stock"]["grade"]["legal"] for z,g in zip(rows,grades)))
    out = dict(n=len(rows), visible=len(deltas), stronger=stronger,
               advance=len(deltas)>=12 and stronger>=.75*len(deltas),
               scores=scores, cpu_s=sum(z["cpu_s"] for z in rows), change=deltas)
    _write(ROOT/"results.json",out)
    print(out)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("design","run","report"))
    cli.add_argument("--part",type=int,choices=(0,1),default=0)
    args = cli.parse_args()
    if args.stage == "run":
        run(args.part)
    elif args.stage == "design":
        design()
    else:
        report()
