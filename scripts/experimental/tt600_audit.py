"""Recompute decisions and paired scores, then independently reissue changed paid actions."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt600_local_practice as T, tt462_streak_witness as witness
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


def row(role, i, s, parent, cells, calibration):
    f = T.path(role,i)
    r = _read(f)
    assert (r["protocol"],r["role"],r["index"],r["before"]) == (_hash(T.PLAN),role,i,digest_json(cells))
    p = r["point"]
    assert p["card"]==dict(parent["card"],reply_seed=s["reply_seed"]) and p["shot"]==parent["shot"]
    for req in p["placements"]["requested"]:
        assert req["target"]==(s["target"] if req["leg"]==0 else list(T.DRAW(p["card"],req["leg"])))
    credits = rally_outcomes(p["events"])
    assert r["score"] == (credits[0] if credits else None)
    native = witness.native_stats(p["events"],truncated=p["reason"]=="timeout")
    witness.validate_record(dict(stats=native),p,0)
    target = T.A.receipts.pair_result(p,0)
    d = p["windows"][0] if p["windows"] else None
    if d is not None:
        assert d==dict(t=d["t"],**T.choose(cells,d["cue"],role,s["ticket"],calibration))
        if credits and s["ticket"] is not None and p["changed"]:
            T.update(cells,d,credits[0]["reward"],credits[0]["powered"],r["quality"])
    assert r["after"]==cells
    delivered = p["placements"]["delivered"]
    return dict(sha256=_hash(f), mode=d and d["mode"],cell=d and d["cell"],changed=p["changed"],
                cue=d and digest_json([d["cue"],d["t"],p["actions"][:d["t"]]]),
                movement=d and d["law"] and digest_json(d["law"]), quality=r["quality"],
                legal=target and target["legal"], answered=target and target["powered"],
                next_legal=target and target["next_legal"], incoming=target and target["incoming"],
                bounce=target and delivered[0]["near_bounce"]["location"], actions=digest_json(p["actions"]),
                point_returns=p["closing_count"], reason=p["reason"], cpu=p["point_cpu_s"])


def stats(rows,role):
    q = [x[role] for x in rows]
    def delta(against,want):
        return [x["i"] for x in rows if x[role]["legal"] is want and x[against]["legal"] is (not want)]
    return dict(n=len(q), offers=sum(x["legal"] is not None for x in q),
                legal=sum(x["legal"] is True for x in q), answered=sum(x["answered"] is True for x in q),
                next_legal=sum(x["next_legal"] is True for x in q),
                point_returns=[x["point_returns"] for x in q], reasons=Counter(x["reason"] for x in q),
                modes=Counter(str(x["mode"]) for x in q), saves=delta("tt553",True), losses=delta("tt553",False),
                vs_blind_gain=delta("blind",True), vs_blind_loss=delta("blind",False), cpu=sum(x["cpu"] for x in q))


def report(plan):
    cells = {role:[] for role in T.ROLES}
    rows = []
    for i,s in enumerate(plan["schedule"]):
        parent = plan["parents"][s["family"]]
        r = {role:row(role,i,s,parent,cells[role],plan["calibration"]) for role in T.ROLES}
        for field in ("cue","incoming"):
            assert len({v[field] for v in r.values()})==1
        for v in r.values():
            if v["mode"] in ("stock","unsupported",None):
                assert v["actions"]==r["tt553"]["actions"]
        rows.append(dict(i=i,stage=s["stage"],family=s["family"],**r))
    groups = {}
    for stage in dict.fromkeys(x["stage"] for x in rows):
        subset = [x for x in rows if x["stage"]==stage]
        groups[stage] = {role:stats(subset,role) for role in T.ROLES}
        for role,y in groups[stage].items():
            print(stage,role,y["legal"],y["saves"],y["losses"],y["modes"],sum(y["point_returns"]))
    families = {}
    for label in plan["parents"]:
        q = [x["tt553"] for x in rows if x["family"]==label and x["stage"]!="againA" and x["tt553"]["incoming"]]
        b = np.array([x["bounce"] for x in q])
        families[label] = dict(assigned_offers=len(q), distinct_arrivals=len({x["incoming"] for x in q}),
                               distinct_cues=len({x["cue"] for x in q}), span_m=np.ptp(b,axis=0).tolist() if q else None)
    return dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),families=families,groups=groups,rows=rows)


def reissue(rows,plan):
    S = T.A.S
    ready = _read(S.C.NEAR.source.PLAN)["ready"]
    proofs = []
    with (S.C.speed.fast_court(),witness.court(ready) as (arena,cad),S.C.NEAR.local.partner.enabled([])):
        for x in rows:
            i = x["i"]
            def draw(card,leg):
                return tuple(plan["schedule"][i]["target"]) if leg==0 else T.DRAW(card,leg)
            seen = set()
            for role in T.ROLES:
                y = x[role]
                if not y["legal"] or not y["changed"] or y["actions"] in seen:
                    continue
                p = _read(T.path(role,i))["point"]
                with patch.object(S.M.C.core,"draw",draw), patch.object(witness.motor,"draw",draw):
                    proof = witness.replay_point(arena,cad,p,role)
                witness.validate_record(proof,p,0)
                assert proof["clearance"]["clear"]
                proofs.append(dict(assignment=i,source=y["sha256"],**proof))
                seen.add(y["actions"])
    return proofs


if __name__ == "__main__":
    protocol = _read(T.PLAN)
    assert protocol["pins"]==T.pins() and T.gate()
    result = report(protocol)
    _write(T.ROOT/"audit.json",result)
    _write(T.ROOT/"signed.json.gz",dict(audit=_hash(T.ROOT/"audit.json"),proofs=reissue(result["rows"],protocol)))
