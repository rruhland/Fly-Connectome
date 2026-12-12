"""Native reissue of TT667 training targets across both prior approaches on identical flights."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt667_preparation_authority as H
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

T,O = H.T.T,H.old
S,A = O.S,O.A
ROOT = Path("artifacts/tt668_native_crossover")
PLAN = ROOT/"protocol.json"
ROLES = ("stock","guide")
VALUES = ("original","target")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    hard = H.check()["missing"]
    r = _read(H.ROOT/"summary.json")
    assert r["advance"] and r["protocol"]==_hash(H.PLAN)
    files = [Path(__file__),Path(T.__file__),T.MODEL,Path(O.__file__),H.PLAN,H.ROOT/"summary.json",
             *(H.ROOT/f for f in r["files"])]
    assert all(_hash(H.ROOT/f)==v for f,v in r["files"].items())
    _write(PLAN,dict(hard=hard,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Training diagnostic. On all 59 TT652 pairs cross the original and chosen TT667 optical "
               "drives with stock and guided ten-tick prefixes. Exact native historical commands through "
               "handoff. Use the same feedback gain on current encoders independently in each branch, "
               "hold from +20. Save actions and native event hashes. Reissue all 20 hard tapes. "
               "Audit landing width retrospectively. No qualification or claimed policy.",
        gate="Prioritize learning preparation if guide + target earns >=3/5 unresolved, >=2 net over "
             "stock + target there and >=49/54 elsewhere. Also compare with guide + original to "
             "distinguish gains from selecting a new finish."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def execute(c,state,h,drive,actor,replay):
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    O.load(a,state)
    prev,ref = np.array(h[-2]["q"]),np.array(h[-1]["ref"])
    tape = []
    for j in range(170):
        q = a.joints.copy()
        u = actor.act("optical",drive[j],q,prev,ref,(stride,lo,hi)) if j<10 else np.zeros(6)
        if j<10:
            tape.append(u.tolist())
        end,cap,info = O.advance(a,u)
        assert not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
        if end or any(e["kind"]=="legal_return" and e["side"]==1 for e in info["events"]):
            break
    offers = O.rally_outcomes(a.events)
    assert len(offers)==c["leg"]+1 and offers[-1]["reward"] is not None
    d = a.point_placements()["delivered"][c["leg"]]
    assert A.receipts.arrival(a.events,d)==c["arrival"]
    legal = offers[-1]["legal"]
    landing = next(e["location"] for e in reversed(a.events)
                   if e["kind"]=="legal_return" and e["side"]==1) if legal else None
    events = digest_json(a.events)
    if replay:
        out = O.branch(c,state,np.array(tape))
        assert (out["legal"],out["events"],out["ticks"])==(legal,events,j+1)
    return dict(legal=legal,landing=landing,events=events,ticks=j+1,tape=tape,replayed=replay)


def run(part):
    p = check()
    cases = O.check()["cases"]
    S.C.worker([part])
    actor = T.Policy()
    for v in _read(H.ROOT/f"lessons-{part}.json.gz")["rows"]:
        j,i = v["j"],v["i"]
        f = ROOT/f"trial-{j:02}.json.gz"
        if f.exists():
            assert _read(f)["protocol"]==_hash(PLAN)
            continue
        start = process_time()
        with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
            c = cases[j]
            assert v["arrival"]==c["arrival"]
            states,h = O.prepare(c,_read(O.source(j)))
            assert h==_read(O.ROOT/f"case-{j:02}.json.gz")["history"]
            rows = {dst:{role:execute(c,states[dst],h[dst],np.array(v[role]).reshape(10,5),actor,
                                      i in p["hard"]) for role in VALUES} for dst in ROLES}
            _write(f,dict(protocol=_hash(PLAN),i=i,j=j,parent=c["parent"],arrival=c["arrival"],
                          results=rows,cpu=process_time()-start))
            print(j,flush=True)


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run(int(sys.argv[1]))
