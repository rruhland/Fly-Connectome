"""Replicate the TT658 late-only arm on a separate opening roster and inspect continuation."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import tt658_report as prior, tt648_native_finish as old, tt612_report as verify
from .tt4_transfer_trial import _read, _write, _hash

T = prior.T
A,S = T.A,T.S
ROOT = Path("artifacts/tt659_late_confirmation")
PLAN = ROOT/"protocol.json"


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    T.check()
    p = old.check()
    previous = T.ROOT/"summary.json"
    earlier = _read(previous)
    assert earlier["stats"]["late"]["saved"]==6 and earlier["stats"]["late"]["lost"]==0
    parents = {r["parent"] for r in earlier["rows"]}
    assert parents.isdisjoint({c["parent_id"] for c in p["cases"]})
    files = [Path(__file__),T.PLAN,Path(T.__file__),T.BANK,previous,old.PLAN,old.ROOT/"summary.json",
             Path(prior.__file__),Path(verify.__file__)]
    _write(PLAN,dict(cases=p["cases"],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="TT658 late-only feedback with visual refresh at +15 emerged in a retrospective comparison. "
               "Freeze it. Use all 24 separate historical TT595 openings with live optics, native TT478 and "
               "TT553 for the following offer. Compare earlier stock, TT612 overlap and TT648 results. "
               "Reissue changes from stock and audit clearance. No online learning or qualification.",
        gate="Require >=21 paid to exceed overlap, <=1 stock success lost and >=14 legal following returns. "
             "Only then test feedback in continuous games on historical starts."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    T.check()
    old.check()
    return p


def play(c,bank):
    src = _read(old.history.ROOT/f'{c["id"]}-stock.json.gz')
    player = T.Player(bank,"late")
    with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
        snap = A.snapshot(c)
        assert snap["cut"]==src["cut"]
        with patch.object(A.skill,"direct",player):
            r = A.branch(c,"late",None,{"late":None},snap)
    assert r["scorable"] and r["target"]["incoming"]==c["arrival"]
    assert r["actual_suffix"][:10]==src["actual_suffix"][:10]
    return dict(r,trace=player.trace)


def run(part):
    p = check()
    bank = T.Bank()
    S.C.worker([part])
    for c in p["cases"][part::4]:
        f = ROOT/f'{c["id"]}-late.json.gz'
        if not f.exists():
            start = process_time()
            _write(f,dict(play(c,bank),protocol=_hash(PLAN),cpu=process_time()-start))
        assert _read(f)["protocol"]==_hash(PLAN)
        print(c["id"],flush=True)


def report():
    p = check()
    bank = T.Bank()
    earlier = {v["id"]:v for v in _read(old.ROOT/"summary.json")["rows"]}
    rows = []
    for c in p["cases"]:
        i = c["id"]
        f = ROOT/f"{i}-late.json.gz"
        r = _read(f)
        assert r["protocol"]==_hash(PLAN) and r["target"]==A.receipts.pair_result(r,c["leg"])
        trace = r["trace"]
        for v in trace:
            t = v["i"]
            sensor = r["public_suffix"][t]
            state = T.B.body(sensor["q"],r["public_suffix"][t-1]["q"],sensor["ref"])
            np.testing.assert_array_equal(v["state"],state)
        prior.verify(bank,"late",dict(trace=trace,observed=[v["x"] for v in r["public_suffix"]],
                                     commands=r["actual_suffix"]))
        active = {v["i"] for v in trace}
        assert all(v["change"]==0. for j,v in enumerate(r["public_suffix"]) if j not in active)
        older = earlier[i]
        assert older["stock"]["incoming"]==c["arrival"]==r["target"]["incoming"]
        rows.append(dict(id=i,late=r["target"],stock=older["stock"],overlap=older["overlap"],
                         prior=older["prior"],sha256=_hash(f),cpu=r["cpu"],controls=len(trace)))
    stats = {role:dict(legal=sum(v[role]["legal"] for v in rows),answered=sum(v[role]["powered"] for v in rows),
             next_legal=sum(v[role]["next_legal"] is True for v in rows),
             offered=sum(v[role]["next_legal"] is not None for v in rows),
             saved=[v["id"] for v in rows if v[role]["legal"] and not v["stock"]["legal"]],
             lost=[v["id"] for v in rows if v["stock"]["legal"] and not v[role]["legal"]])
             for role in ("stock","overlap","prior","late")}
    v = stats["late"]
    advance = v["legal"]>=21 and len(v["lost"])<=1 and v["next_legal"]>=14
    print(stats,advance,flush=True)
    _write(ROOT/"summary.json",dict(protocol=_hash(PLAN),stats=stats,rows=rows,advance=advance,
                                    cpu=sum(v["cpu"] for v in rows)))
    return stats


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","report","0","1","2","3"])
    v = ap.parse_args().mode
    if v=="design":
        design()
    elif v=="report":
        import sys
        verify.signed_changed(sys.modules[__name__],report(),("late",))
    else:
        run(int(v))
