"""Test a precomputed feedback policy for transporting a successful stroke between arm postures."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt653_body_feedback as B
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

T = B.T
ROOT = Path("artifacts/tt654_track_donor")
PLAN = ROOT/"protocol.json"
ROLES = ("donor","reference","lag","feedback")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    B.check()
    assert _read(B.MODEL)["advance"]
    past = T.ROOT/"summary.json"
    s = _read(past)
    assert s["protocol"]==_hash(T.PLAN) and not s["advance"]
    files = [Path(__file__),T.PLAN,past,B.PLAN,B.MODEL,Path(T.__file__),Path(B.__file__)]
    failures,paid = [],[]
    for i in range(59):
        f = T.ROOT/f"case-{i:02}.json.gz"
        assert _hash(f)==s["files"][f.name]
        files.append(f)
        cases = [dict(i=i,dst=v["dst"],finish=v["finish"],kept=v["results"]["reference"]["legal"])
                 for v in _read(f)["rows"] if v["source"]]
        if not cases:
            continue
        c = min(cases,key=lambda v:(v["kept"],digest_json([654,v])))
        (paid if c["kept"] else failures).append(c)
    paid = sorted(paid,key=lambda v:digest_json([6541,v]))[:len(failures)]
    _write(PLAN,dict(cases=failures+paid,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="One successful same-ball donor per TT652 arrival. First take every distinct arrival with at "
               "least one failed absolute reference crossover and then a matched number of retained arrivals. "
               "Compare absolute references, the TT653 feedback limited to reference deviations and full "
               "measured feedback. At +10 use the donor's actual public encoder, increment and reference "
               "memory at each step. No live planning. Reissue source and reference under native physics. "
               "Check pre-contact joint and increment tracking up to the earliest of +8 controls or the last "
               "tick before either donor or any tested arm contact. Contact used in diagnostics alone.",
        gate="Require feedback rescue >=half reference failures, preserve >=90 percent successful references, "
             "beat reference-only slow gain on total legal and reduce median paired scaled tracking error by "
             ">=15 percent on failed crosses. All donor commands must reproduce under zero deviation. An "
             "oracle supplies the paid donor. No conclusion on selecting donors for an unseen ball."))
    print(len(failures),len(paid))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def active(role,base,k,difference):
    if role=="lag":
        # Reference deviation is the sum of encoder deviation and tracking lag deviation.
        difference = np.r_[np.zeros(10),difference[:5]+difference[10:]]
    elif role!="feedback":
        raise ValueError(role)
    u = np.array(base,dtype=float)
    u[:5] = np.clip(u[:5]-k@difference,-.8,.8)
    return u


def play(c,state,h,role,tape,gain,donor=None):
    a,(_,_,stride,lo,hi) = T.S.M.WORLD[0]
    T.load(a,state)
    prev = h[-2]["q"]
    ref = np.array(h[-1]["ref"])
    samples = []
    moves = []
    for j in range(170):
        q = a.joints.copy()
        if j<T.N:
            z = B.body(q,prev,ref)
            samples.append(z.tolist())
            if role in ("donor","reference"):
                u = tape[j]
            else:
                u = active(role,tape[j],gain,z-np.asarray(donor[j]))
            moves.append(u.tolist())
        else:
            u = np.zeros(6)
        end,cap,info = T.advance(a,u)
        assert not cap
        prev = q
        ref = np.clip(ref+stride*u,lo,hi)
        if end or any(e["kind"]=="legal_return" and e["side"]==1 for e in info["events"]):
            break
    offers = rally_outcomes(a.events)
    assert len(offers)==c["leg"]+1 and offers[-1]["reward"] is not None
    d = a.point_placements()["delivered"][c["leg"]]
    assert T.A.receipts.arrival(a.events,d)==c["arrival"]
    return dict(legal=offers[-1]["legal"],hit=(d["near_contact"] or {}).get("step"),samples=samples,
                commands=moves,events=digest_json(a.events))


def trial(spec,c,k):
    start = process_time()
    i,dst,name = spec["i"],spec["dst"],spec["finish"]
    src = next(v for v in T.C.PREP if v!=dst)
    z = _read(T.source(i))
    states,h = T.prepare(c,z)
    limits = T.S.M.WORLD[0][1][2:]
    original = _read(T.ROOT/f"case-{i:02}.json.gz")
    assert h==original["history"]
    crossed = next(v for v in original["rows"] if v["dst"]==dst and v["finish"]==name)
    lesson = z["results"][src][name]
    tape = np.array(lesson["commands"][10:10+T.N])
    donor = play(c,states[src],h[src],"donor",tape,k)
    assert donor["legal"] and donor["events"]==lesson["events"] and len(donor["samples"])==T.N
    for u in tape:
        np.testing.assert_array_equal(active("feedback",u,k,np.zeros(15)),u)
    ref = T.transfer(tape,"reference",h[src][-1],h[dst][-1],limits)
    rows = {"donor":donor}
    for role in ROLES[1:]:
        rows[role] = play(c,states[dst],h[dst],role,ref if role=="reference" else tape,k,donor["samples"])
    assert rows["reference"]["events"]==crossed["results"]["reference"]["events"]
    assert rows["reference"]["legal"]==spec["kept"]
    before = min([8]+[v["hit"]-z["cut"]["t"]-11 for v in rows.values() if v["hit"] is not None])
    assert before>=0
    return dict(spec=spec,parent=c["parent"],rows=rows,before=before,cpu=process_time()-start)


def run(part):
    p = check()
    cases = _read(T.PLAN)["cases"]
    gain = np.array(_read(B.MODEL)["gain"])
    T.S.C.worker([part])
    for spec in p["cases"][part::4]:
        i = spec["i"]
        f = ROOT/f"case-{i:02}.json.gz"
        if not f.exists():
            with patch.object(T.S.M.C.core,"draw",T.A.DRAW), T.S.C.NEAR.local.partner.enabled([]):
                _write(f,dict(trial(spec,cases[i],gain),protocol=_hash(PLAN)))
        assert _read(f)["protocol"]==_hash(PLAN)
        print(i,flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))
