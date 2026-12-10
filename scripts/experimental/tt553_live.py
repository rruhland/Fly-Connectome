"""Teacher-free independent complete games after supported relative physical practice."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import tt553_preference_fit as F, tt549_signed_onset as live
from . import tt553_direct_development as practice_pupil
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

S=F.R.S
ROOT=F.ROOT
PLAN=ROOT/"fresh-protocol.json";RESULT=ROOT/"fresh-results.json"
SEED=5537604;RESIDUE=4


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p["pins"].items()):raise ValueError("Changed frozen preference player")
        return p
    grade=_read(F.DIAG);physical=_read(practice_pupil.OUT)
    if not physical["advance"] or grade["model_sha256"]!=_hash(F.TRAIN):raise ValueError("Insufficient physically transferable action support")
    pool,raw=S.match.measured()
    _,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    namespace=S.C.NEAR.source.G
    paths=set(namespace.manifests(before=553))
    for d in ROOT.parent.glob("tt[45][0-9][0-9]_*"):
        if d==ROOT:continue
        for pat in ("**/*protocol.json","*plan.json","*allocation*.json","*starts.json",
                    "**/streak-*.json.gz","**/stream-*.json.gz","**/fresh-*-stock.json.gz"):
            paths.update(d.glob(pat))
    def exclusion(v):
        if isinstance(v,list):
            for a in v:
                if isinstance(a,(dict,list)):exclusion(a)
        if isinstance(v,dict):
            for k,z in v.items():
                if k in ('continuation','continuation_ids','reserve_ids') and isinstance(z,list) and len(z)<=256:
                    deny.update(i for i in z if isinstance(i,int))
                elif isinstance(z,(dict,list)):exclusion(z)
    for f in sorted(paths):
        src=_read(f);exclusion(src)
        for c in namespace.fresh.records(src):
            i=c.get("id",c.get("release"))
            if isinstance(i,int):deny.add(i)
            seeds.update(c[k] for k in ('seed','reply_seed') if isinstance(c.get(k),int))
    deny.update(c['id'] for c in F.R.seal()['assignments'])
    def finger(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    unique={finger(i) for i in deny if i in raw}
    rng=np.random.default_rng(SEED);ids=[]
    for j in rng.permutation(sorted(i for i in pool.eligible(raw,deny,limits) if i%16==RESIDUE)):
        i=int(j);carry=finger(i)
        if carry in unique:continue
        unique.add(carry);ids.append(i)
        if len(ids)==18:break
    if len(ids)!=18:raise ValueError(f"Only {len(ids)} genuinely unused starts in reserved residue")
    def seed():
        while (u:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(u);return u
    A=[dict(pool.card(i,"full",j,seed()),index=j,opening="random",profile="reach",
            exposure=("compact","lateral")[j%2],reply_seed=seed()) for j,i in enumerate(ids[:6])]
    p=dict(schema="tt553-independent-relative-preference-games",seed=SEED,residue=RESIDUE,assessment=A,
        shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in A},
        continuation_ids=ids[6:],physical_fingerprints={str(i):finger(i)for i in ids},
        pins={str(n):_hash(n) for n in (Path(__file__),Path(F.__file__),F.TRAIN,F.DIAG,F.R.PLAN,F.R.RESULT,practice_pupil.PLAN,practice_pupil.OUT,
             Path(live.__file__),Path(S.C.NEAR.local.partner.__file__),S.V.CAM_CHECKPOINT)},
        study="All six untouched measured starts run in both unchanged TT503 and teacher-free closed-loop relative learner. No fitted credit or privileged cue during game. Native win-carry rules count legal winners even if opponent cannot reply. Check actual current then next legally paid on exact matched receipts, whole streak and zero rates. All six assigned outcomes retained. No re-tuning.",
        promotion="Higher typical direct full play without paid opening loss and with at least one newly paid exact same arrival, after identifying with signed replay. This small mechanistic panel is not population qualification.")
    _write(PLAN,p);return p


def dest(i,role):return ROOT/f"fresh-{i:02d}-{role}.json.gz"


def play(core):
    p=seal()
    S.C.worker([core])
    for i,c in enumerate(p['assessment']):
        for role in (('stock','learned') if i%2==0 else ('learned','stock')):
            f=dest(i,role)
            a=_read(f) if f.exists() else dict(index=i,role=role,protocol_sha256=_hash(PLAN),points=[],complete=False,returns=0)
            if a['protocol_sha256']!=_hash(PLAN):raise ValueError("Wrong fresh tape")
            if a["points"] and a["points"][-1]["reason"]=="timeout":raise ValueError("Actual unresolved game preserved")
            S.match.verify_stream(a,p,i)
            first=True
            while not a["complete"]:
                j=len(a["points"])
                card,shot=S.match.serve(p,i,j)
                if role=="stock":r=live.point(card,shot,role,j,a["returns"])
                else:
                    with patch.object(live,"Player",F.Player):
                        r=live.point(card,shot,role,j,a["returns"])
                a["points"].append(r);a.update(complete=r["reason"]=="arm_fault",returns=r["closing_count"])
                _write(f,a)
                if r["reason"]=="timeout":raise ValueError("Actual timeout preserved")
                S.match.verify_stream(a,p,i);first=False
            print("TT553 fresh",i,c["id"],role,a["returns"],flush=True)


def report():
    p=seal();rows=[];baseline=[];learned=[]
    for i,c in enumerate(p["assessment"]):
        a,b=[_read(dest(i,r)) for r in ("stock","learned")]
        if not (a["complete"] and b["complete"]):raise ValueError("Missing full enrolled points")
        baseline.append(a);learned.append(b)
        z=live.match_pair(a,b)
        rows.append(dict(id=c["id"],index=i,width=c["exposure"],stocks=a["returns"],learned=b["returns"],
            registered_paired=z,activation_clocks=sum(sum(w["max_delta"]>.025 for w in r['onsets'])for r in b["points"])))
    out=dict(rows=rows,stock=live.census.scores(baseline),learned=live.census.scores(learned),
       timing={k:live.census.timings(v)for k,v in {'stock':baseline,'learned':learned}.items()},
       protocol_sha256=_hash(PLAN))
    _write(RESULT,out);print("TT553 fresh",out["stock"]["scores"],out["learned"]["scores"],flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__);a.add_argument("stage",choices=("seal","play","report"));a.add_argument("--core",type=int,default=0)
    q=a.parse_args()
    if q.stage=="play":play(q.core)
    else:globals()[q.stage]()
