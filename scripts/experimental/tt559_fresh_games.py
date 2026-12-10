"""Whole teacher-free held games for a qualified second learned motor readout."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import tt559_direct_transfer as F, tt556_relative_replication as native
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=F.ROOT
PLAN=ROOT/"fresh-protocol.json";RESULT=ROOT/"fresh-results.json"
SEED=5597711;RESIDUE=6
S=native.S


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError("Changed fresh qualification")
        return p
    q=_read(F.RESULT)
    if not q["advance"] or q["model_sha256"]!=_hash(F.MODEL):raise ValueError("No genuine held acquired motor capability")
    pool,raw=S.match.measured();_,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    ns=S.C.NEAR.source.G;files=set(ns.manifests(before=559))
    for d in ROOT.parent.glob("tt[45][0-9][0-9]_*"):
        if d==ROOT:continue
        for k in ("**/*protocol.json","*plan.json","*allocation*.json","*starts.json",
                  "**/streak-*.json.gz","**/stream-*.json.gz","**/fresh-*-stock.json.gz"):
            files.update(d.glob(k))
    def reserves(r):
        if isinstance(r,list):
            for z in r:
                if isinstance(z,(list,dict)):reserves(z)
        if isinstance(r,dict):
            for k,v in r.items():
                if k in ("continuation_ids","reserve_ids","reserved_ids","continuation") and isinstance(v,list) and len(v)<=256:
                    deny.update(i for i in v if isinstance(i,int))
                elif isinstance(v,(list,dict)):reserves(v)
    for f in sorted(files):
        src=_read(f);reserves(src)
        for c in ns.fresh.records(src):
            i=c.get('id',c.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(c[k]for k in ("seed","reply_seed")if isinstance(c.get(k),int))
    disjoint_sources={
        "tt557":Path("artifacts/tt557_online_course/protocol.json"),
        "tt556":native.PLAN,
        "tt561":Path("artifacts/tt561_signed_advantage/protocol.json"),
    }
    reserved={}
    for name,f in disjoint_sources.items():
        old=_read(f);rr=old.get("decks",{}).get("fresh",old)
        held=[c for k in ("assessment","practice","held","retention") for c in rr.get(k,[]) if isinstance(c,dict)]
        reserved[name]={c["id"]for c in held if isinstance(c.get("id"),int)}|set(rr.get("continuation_ids",[]))
        deny.update(reserved[name])
    deny.update(r["id"]for r in F.R.seal()["cases"])
    rng=np.random.default_rng(SEED)
    def fingerprint(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items()if k!='id'})
    seen={fingerprint(i)for i in deny if i in raw};ids=[]
    for k in rng.permutation(sorted(i for i in pool.eligible(raw,deny,limits)if i%16==RESIDUE)):
        i=int(k);q=fingerprint(i)
        if q in seen:continue
        seen.add(q);ids.append(i)
        if len(ids)==32:break
    if len(ids)<24:raise ValueError("Insufficient genuinely new physical releases")
    def seed():
        while (u:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(u);return u
    A=[dict(pool.card(i,"full",j,seed()),index=j,opening="random",profile="reach",
            exposure=("compact","lateral")[j%2],reply_seed=seed())for j,i in enumerate(ids[:12])]
    p=dict(schema="tt559-fresh-closed-loop-teacher-free-transfer",residue=RESIDUE,seed=SEED,assessment=A,
        shots={str(c["id"]):pool.rotate(raw[c["id"]])for c in A},continuation_ids=ids[12:],
        fingerprints={str(i):fingerprint(i)for i in ids},checked_sources=len(files),
        explicitly_disjoint={name:dict(previous_ids=len(old),intersection_ids=sorted(set(ids)&old),
                              intersection_physical_signatures=sorted({fingerprint(i)for i in ids}&{fingerprint(i)for i in old if i in raw}),
                              sha256=_hash(disjoint_sources[name]))for name,old in reserved.items()},
        pins={str(f):_hash(f)for f in (Path(__file__),Path(F.__file__),F.PLAN,F.MODEL,F.RESULT,F.R.PLAN,Path(native.live.__file__),
             native.F.TRAIN,Path(S.C.NEAR.local.partner.__file__),S.V.CAM_CHECKPOINT)},
        exam="Twelve disjoint new normal assigned full win-carry streaks, six each width, same original 30Hz camera pipeline and qualified TT478. Both teacher-free arms use the exact ordinary TT553 base. The additional frozen body-context feedback has access only to current/previous public camera, measured joints, command history. No scoring-trigger at deployment. Compare both across all starts, preserve identical opening and learned wide paid control skill. Ordinary full games only; no targeted draws.",
        outcome="No tuning once frozen. Judge median, exact newly paid real ball, missed legal old and new, both widths, total, no-feed, ≥5 and ≥10. Additional actual exposure isn't evidence of retained skill if a trusted previously paid return is spoiled.")
    _write(PLAN,p);return p


def path(i,role):return ROOT/f"fresh-{i:02d}-{role}.json.gz"


def play(core):
    p=seal();S.C.worker([core])
    with patch.object(native.live,"Player",F.Player):
        for i,c in enumerate(p["assessment"]):
            for role in (("learner","advanced") if i%2==0 else ("advanced","learner")):
                f=path(i,role);g=_read(f) if f.exists() else dict(index=i,role=role,points=[],returns=0,complete=False,
                    protocol_sha256=_hash(PLAN),model_sha256=_hash(F.MODEL))
                if (g["protocol_sha256"],g["model_sha256"])!=(_hash(PLAN),_hash(F.MODEL)):raise ValueError("Changed frozen policy")
                if g['points'] and g["points"][-1]["reason"]=="timeout":continue
                S.match.verify_stream(g,p,i)
                while not g["complete"]:
                    j=len(g["points"]);card,shot=S.match.serve(p,i,j)
                    z=native.live.point(card,shot,role,j,g["returns"]);g["points"].append(z)
                    g.update(returns=z["closing_count"],complete=z["reason"]=="arm_fault")
                    _write(f,g)
                    if z["reason"]=="timeout":break
                    S.match.verify_stream(g,p,i)
                print("TT559 fresh",i,c["id"],role,g["returns"],flush=True)


def report():
    p=seal();rows=[];paired={r:[]for r in ("learner","advanced")}
    for i,c in enumerate(p["assessment"]):
        a,b=[_read(path(i,r))for r in paired]
        ok=a["complete"] and b["complete"]
        if ok:
            paired["learner"].append(a);paired["advanced"].append(b)
        rows.append(dict(id=c["id"],width=c["exposure"],scores=[a["returns"],b["returns"]],
            delta=b["returns"]-a["returns"] if ok else None,paired=native.live.match_pair(a,b) if ok else None,
            trajectory=native.trajectories(a,b),new_controls=sum(sum(v["max_delta"]>.025 for v in x["onsets"])for x in b["points"])))
    def score(X):
        q=native.historical.scores(X);q["total"]=sum(q["scores"]);return q
    O=dict(protocol_sha256=_hash(PLAN),rows=rows,paired=native.compare(rows,"fresh"),roles={r:dict(all=score(q),
        **{v:score([g for g in q if g["points"][0]["card"]["exposure"]==v]) for v in ("compact","lateral")})for r,q in paired.items()})
    _write(RESULT,O);print("TT559 fresh",[(r,q["all"]["median"],q["all"]["total"])for r,q in O["roles"].items()],flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=("seal","play","report"));a.add_argument("--core",type=int,default=0)
    q=a.parse_args()
    if q.stage=="play":play(q.core)
    else:globals()[q.stage]()
