"""Test whether varying the opponent request produces repeatable physical opening practice."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt601_movement_transfer as V, tt571_consolidation as G, tt256_reachable_opponent as far
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

A = G.A
ROOT = Path("artifacts/tt684_local_openings")
PLAN = ROOT/"protocol.json"
FAMILIES = (12369,14639)
WIDTH = np.array([.03,.006,.006,.04])


def variation(card,offset):
    target = np.asarray(V.DRAW(card,0))+offset
    lo,hi = np.array(far.BOUNDS).T
    if not np.all((lo<=target)&(target<=hi)):
        raise ValueError("Outside the physical opponent's training request bounds")
    return target.tolist()


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(__file__),Path(G.__file__),Path(V.__file__),Path(A.__file__),Path(A.roster.H.live.__file__),
             Path(A.skill.P.__file__),A.skill.P.TRAIN,V.search.PLAN,Path("artifacts/tt600_local_practice/PROPOSAL.md")]
    cases = []
    rng = np.random.default_rng(684)
    registry = _read(V.search.PLAN)
    for family in FAMILIES:
        c, = [v for v in registry["cases"] if v["id"]==family]
        assert c["leg"]==0 and c["point"]==0
        origin = Path(c["origin"])
        files.append(origin)
        old = _read(origin)["points"][0]
        assert not rally_outcomes(old["events"])[0]["legal"]
        for j,lateral in enumerate((0.,-.9,.9,-.45,.45)):
            offset = WIDTH*rng.uniform(-1.,1.,4) if j else np.zeros(4)
            offset[0] = lateral*WIDTH[0]
            cases.append(dict(family=family,j=j,origin=str(origin),offset=offset.tolist(),
                              request=variation(old["card"],offset)))
    _write(PLAN,dict(cases=cases,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Return to the two proposed TT600 opening fixtures. Reissue each original point and "
               "four precommitted opening request offsets (up to 27 mm sideways). No seed or serve "
               "change. Keep the same TT478 physical solver and ordinary subsequent requests. "
               "Run literal TT553 from ready to natural point end using live vision without saved states. "
               "Verify each control point against the original signed actions and native events. "
               "Apply TT601 physical proximity rules only retrospectively. No qualification.",
        gate="Require exact original replay, >=3 distinct material local opening flights of four "
             "per family and >=2 TT553 opening failures per family among the four variations. "
             "Otherwise reject these local practice fixtures. No teacher or donor action allowed."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


class Capture(G.Policy):
    def __init__(self):
        super().__init__(None)
        self.observations = []

    def command(self,x,q,ref,stride,lo,hi):
        u = super().command(x,q,ref,stride,lo,hi)
        self.observations.append(dict(x=x.tolist() if x is not None else None,q=q.tolist(),ref=ref.tolist()))
        return u


def episode(card,shot,target,actor):
    def draw(c,leg):
        return tuple(target) if leg==0 else V.DRAW(c,leg)
    with patch.object(A.S.C.plan,"DRAW",draw),patch.object(A,"DRAW",draw):
        point = G.episode(card,shot,0,0,actor)
    assert point["reason"]!="timeout"
    assert all(list(draw(card,r["leg"]))==r["target"] for r in point["placements"]["requested"])
    assert len(actor.observations)==len(point["actions"])
    return dict(point,public=actor.observations)


def run(part):
    p = check()
    A.S.C.worker([part])
    for i,c in enumerate(p["cases"]):
        if i%4!=part:
            continue
        f = ROOT/f"point-{i:02}.json.gz"
        if f.exists():
            assert _read(f)["protocol"]==_hash(PLAN)
            continue
        start = process_time()
        old = _read(Path(c["origin"]))["points"][0]
        point = episode(old["card"],old["shot"],c["request"],Capture())
        if not c["j"]:
            assert all(digest_json(point[k])==digest_json(old[k]) for k in ("actions","events","placements"))
        _write(f,dict(point=point,protocol=_hash(PLAN),cpu=process_time()-start))
        print(i,point["closing_count"],flush=True)


def describe(point,old):
    labels = rally_outcomes(point["events"])
    assert sum(v["legal"] for v in labels)==point["closing_count"]
    if not labels:
        return dict(status="absent")
    d = point["placements"]["delivered"][0]
    delta = V.flight_delta(old["placements"]["delivered"][0]["near_bounce"],d["near_bounce"])
    return dict(status=V.perturbation_status(delta),incoming=A.receipts.arrival(point["events"],d),
                legal=labels[0]["legal"],powered=labels[0]["powered"],returns=point["closing_count"],delta=delta)


def report():
    p = check()
    rows,stats = [],{}
    for i,c in enumerate(p["cases"]):
        f = ROOT/f"point-{i:02}.json.gz"
        z = _read(f)
        assert z["protocol"]==_hash(PLAN)
        old = _read(Path(c["origin"]))["points"][0]
        r = describe(z["point"],old)
        rows.append(dict(r,i=i,j=c["j"],family=c["family"],cpu=z["cpu"],sha256=_hash(f)))
        print(c["family"],c["j"],r["status"],r.get("legal"),r.get("returns"),flush=True)
    for family in FAMILIES:
        variations = [r for r in rows if r["family"]==family and r["j"]]
        local = {r["incoming"] for r in variations if r["status"]=="local"}
        faults = sum(r.get("legal") is False for r in variations)
        stats[str(family)] = dict(local=len(local),faults=faults,advance=len(local)>=3 and faults>=2)
    advance = all(s["advance"] for s in stats.values())
    print(stats,advance)
    _write(ROOT/"summary.json",dict(protocol=_hash(PLAN),rows=rows,stats=stats,advance=advance,
                                   cpu=sum(v["cpu"] for v in rows)))


if __name__=="__main__":
    arg = sys.argv[1]
    if arg=="design":
        design()
    elif arg=="report":
        report()
    else:
        run(int(arg))
