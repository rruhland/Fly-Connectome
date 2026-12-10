"""Replicate the frozen TT553 relative pupil on 24 new and 24 originally paid starts."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import tt553_live as learnt, tt553_preference_fit as F, tt549_onset_report as historical
from . import tt542_shutter_retention as old
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

S=learnt.S;live=learnt.live
ROOT=Path("artifacts/tt556_relative_replication")
PLAN=ROOT/"protocol.json";RESULT=ROOT/"results.json";SENTINEL=ROOT/"stock-parity.json"
SEED=5560917;RESIDUE=0


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError("Changed frozen relative pupil, physics or archived score source")
        return p
    earlier=learnt.seal()
    trained=_read(F.TRAIN)
    if trained["policy_src_sha256"]!=_hash(Path(F.__file__)):raise ValueError("Candidate is not the exact tested TT553 frozen readout")
    practice=[r['id'] for r in F.R.seal()['assignments']]
    pool,raw=S.match.measured();_,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    namespace=S.C.NEAR.source.G
    files=set(namespace.manifests(before=556))
    for d in ROOT.parent.glob("tt[45][0-9][0-9]_*"):
        if d==ROOT:continue
        for pat in ("**/*protocol.json","*plan.json","*allocation*.json","*starts.json",
                    "**/streak-*.json.gz","**/stream-*.json.gz","**/fresh-*-stock.json.gz"):
            files.update(d.glob(pat))
    def reserve(z):
        if isinstance(z,list):
            for a in z:
                if isinstance(a,(dict,list)):reserve(a)
        if isinstance(z,dict):
            for k,a in z.items():
                if k in ('continuation_ids','reserve_ids','reserved_ids','continuation') and isinstance(a,list) and len(a)<=256:
                    deny.update(i for i in a if isinstance(i,int))
                elif isinstance(a,(dict,list)):reserve(a)
    for f in sorted(files):
        z=_read(f);reserve(z)
        for a in namespace.fresh.records(z):
            i=a.get('id',a.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(a[k] for k in ('seed','reply_seed')if isinstance(a.get(k),int))
    deny.update(practice)
    deny.update(c['id'] for c in earlier['assessment'])
    deny.update(earlier['continuation_ids'])
    def signature(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items()if k!='id'})
    seen={signature(i) for i in deny if i in raw}
    rng=np.random.default_rng(SEED);ids=[]
    for q in rng.permutation(sorted(i for i in pool.eligible(raw,deny,limits)if i%16==RESIDUE)):
        i=int(q);fp=signature(i)
        if fp in seen:continue
        seen.add(fp);ids.append(i)
        if len(ids)==48:break
    if len(ids)<36:raise ValueError(f"Only {len(ids)} unrelated measured release+reserve IDs in residue {RESIDUE}")
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(s);return s
    A=[dict(pool.card(i,"full",n,seed()),index=n,opening="random",profile="reach",
            exposure=("compact","lateral")[n%2],reply_seed=seed()) for n,i in enumerate(ids[:24])]
    fresh=dict(assessment=A,shots={str(c["id"]):pool.rotate(raw[c["id"]])for c in A},
        continuation_ids=ids[24:],physical_fingerprints={str(i):signature(i)for i in ids},seed=SEED)
    ret=_read(old.ORIGIN);R=[old.stock(i)for i in range(24)]
    for i,f in enumerate(R):
        g=_read(f)
        if not g['complete'] or not next((q["counted_times"] for q in g["points"]if q["offers"]),[]):
            raise ValueError(f"Expected previously paid completed baseline {i}")
        S.match.verify_stream(g,ret,i)
    files_to_pin=[Path(__file__),Path(learnt.__file__),Path(F.__file__),F.TRAIN,F.DIAG,learnt.PLAN,learnt.RESULT,
                  Path(live.__file__),S.V.CAM_CHECKPOINT,Path(S.C.NEAR.local.partner.__file__),old.ORIGIN,*R]
    p=dict(schema="tt556-frozen-relative-teaching-confirmation",residue=RESIDUE,checked_registry_sources=len(files),
        decks=dict(fresh=fresh),prior_assessment=str(old.ORIGIN),prior_sources=[str(f)for f in R],
        pins={str(f):_hash(f)for f in files_to_pin},
        comparison="24 genuinely unused complete TT478 win-carry streaks on identical measured draws, 12 compact and 12 lateral. Frozen TT553 direct relative pupil against unchanged TT503. Separately run the frozen learner on all 24 TT489/TT503 earlier paid starts using original signed stock results and schedule. One identical current stock parity reissue. No change to pupil, shutter, optimizer, arena, scoring or opponent.",
        analysis="Report each full streak, no-feed/arm/opponent fault, completed and censored, width medians and totals, actual matched receipts separately from divergence, zeros, reached five/ten, and worst whole-play losses/gains. Model lives by current visible inputs and encoder/ref history alone. Use independent native replays as outcome witnesses, not selection. No outcome-based exclusions or score-based tuning.")
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p


def point(card,shot,role,j,count):
    if role=="stock":return live.point(card,shot,role,j,count)
    with patch.object(live,"Player",F.Player):
        return live.point(card,shot,role,j,count)


def sentinel(core):
    p=seal();S.C.worker([core])
    z=_read(Path(p['prior_sources'][0]))["points"][0]
    q=point(z["card"],z["shot"],"stock",0,0)
    fields=["actions","events","placements","counted_times","terminal"]
    match={k:digest_json(q[k])==digest_json(z[k])for k in fields}
    if not all(match.values())or q["captures"].get("rendered_1",0):
        raise ValueError("Current unchanged stock differs from originally paid archive")
    _write(SENTINEL,dict(protocol_sha256=_hash(PLAN),ident=z["card"]["id"],match=match,
          signed_controls=len(q["actions"]),baseline_sha256=_hash(Path(p["prior_sources"][0])),
          original_archive_did_not_log_raw_RGB=True,current_odd_images=0))
    print("TT556 sentinel",z["card"]["id"],len(q["actions"]),flush=True)


def path(stage,i,role):return ROOT/f"{stage}-{i:02d}-{role}.json.gz"


def play(core,part,parts):
    p=seal()
    if _read(SENTINEL)['protocol_sha256']!=_hash(PLAN):raise ValueError("Need exact old baseline verification before runs")
    S.C.worker([core])
    for stage,d in (("fresh",p["decks"]["fresh"]),("retention",_read(Path(p['prior_assessment'])))):
        for i,c in enumerate(d['assessment']):
            if (i//2)%parts!=part:continue
            roles=("stock","learned") if i%2==0 else ("learned","stock")
            if stage=="retention":roles=("learned",)
            for role in roles:
                file=path(stage,i,role)
                r=_read(file) if file.exists() else dict(stage=stage,index=i,role=role,points=[],returns=0,
                         complete=False,protocol_sha256=_hash(PLAN),model_sha256=_hash(F.TRAIN))
                if (r["protocol_sha256"],r["model_sha256"])!=(_hash(PLAN),_hash(F.TRAIN)):raise ValueError("Unrelated cached assessment")
                if r["points"] and r["points"][-1]["reason"]=="timeout":continue
                S.match.verify_stream(r,d,i)
                while not r["complete"]:
                    j=len(r["points"]);card,shot=S.match.serve(d,i,j)
                    q=point(card,shot,role,j,r["returns"])
                    r["points"].append(q)
                    if q["reason"]=="timeout":
                        r.update(returns=None,complete=False,native_censored=True)
                        _write(file,r);break
                    r.update(returns=q["closing_count"],complete=q["reason"]=="arm_fault")
                    S.match.verify_stream(r,d,i);_write(file,r)
                print("TT556",stage,i,c["id"],role,r["returns"],flush=True)


def trajectories(a,b):
    v=[]
    for i,(p,q) in enumerate(zip(a["points"],b["points"])):
        t=next((j for j,(h,k) in enumerate(zip(p["actions"],q["actions"]))if h!=k),None)
        before=None if t is None else float(t/60.)
        if t is None:n=None;delta=None
        else:n=sum(x<=before+1.e-9 for x in p["counted_times"]);delta=float(np.max(abs(np.array(p["actions"][t])-q["actions"][t])))
        v.append(dict(point=i,id=p['card']['id'],first_changed_clock=t,first_changed_s=before,
              prior_paid=n,delta_max=delta,actual_received=[p['offers'],q['offers']],
              separate_actual_point_returns=[len(p['counted_times']),len(q['counted_times'])]))
    return v


def compare(rows,stage):
    A=[q for q in rows if q["delta"] is not None]
    if not A:return {}
    old=np.array([q["scores"][0] for q in A]);learn=np.array([q["scores"][1] for q in A]);dif=learn-old
    C=Counter()
    for r in A:
        for s in r['paired']['exact_receipts']:
            a,b=s['legal'];C[f"all_exact:{int(a)}->{int(b)}"]+=1
            C[f"{'opening' if s['receipt']==1 else 'later'}_exact:{int(a)}->{int(b)}"]+=1
        f=r['paired']['first_playable']
        if f:
            C[f"first_exact_legal:{int(f['legal'][0])}->{int(f['legal'][1])}"]+=f['exact_signed_prefix']
            C["first_playable_same_flight"]+=f['exact_flight']
    rng=np.random.default_rng([SEED,1 if stage=="fresh" else 2])
    groups=[np.array([i for i,r in enumerate(A)if r["width"]==w])for w in ("compact","lateral")]
    sampled=np.concatenate([rng.choice(g,size=(4999,len(g))) for g in groups if len(g)],axis=1)
    ma=old[sampled];mb=learn[sampled]
    def cross(n):
        return dict(both=int(np.sum((old>=n)&(learn>=n))),gained=int(np.sum((old<n)&(learn>=n))),
                    lost=int(np.sum((old>=n)&(learn<n))),neither=int(np.sum((old<n)&(learn<n))))
    largest=lambda j:{k:A[j][k]for k in ("id","width","scores","delta","trajectory")}
    return dict(pairs=len(A),wins=int(np.sum(dif>0)),losses=int(np.sum(dif<0)),ties=int(np.sum(dif==0)),
         matched_receipts=dict(C),threshold5=cross(5),threshold10=cross(10),
         largest_gain=largest(int(np.argmax(dif))),largest_loss=largest(int(np.argmin(dif))),
         mean_paired_ci=np.quantile(np.mean(mb-ma,axis=1),[.025,.975]).tolist(),
         median_difference_ci=np.quantile(np.median(mb,axis=1)-np.median(ma,axis=1),[.025,.975]).tolist())


def report():
    p=seal();report={}
    for stage,d in (("fresh",p["decks"]["fresh"]),("retention",_read(Path(p['prior_assessment'])))):
        outcomes={r:[]for r in ("stock","learned")};rows=[]
        for i,c in enumerate(d["assessment"]):
            file=Path(p["prior_sources"][i]) if stage=="retention" else path(stage,i,"stock")
            a,b=(_read(f) for f in (file,path(stage,i,"learned")))
            ok=a['complete'] and b['complete']
            if ok:
                for r,x in zip(("stock","learned"),(a,b)):
                    S.match.verify_stream(x,d,i);outcomes[r].append(x)
            rows.append(dict(id=c["id"],index=i,width=c["exposure"],scores=[a["returns"],b["returns"]],
                 delta=b["returns"]-a["returns"] if ok else None,completed=[a["complete"],b["complete"]],
                 paired=live.match_pair(a,b) if ok else None,trajectory=trajectories(a,b),
                 actual_cpu_s=[sum(q.get('point_cpu_s',0.)for q in z['points'])for z in (a,b)],
                 activated=sum(sum(w["max_delta"]>.025 for w in q["onsets"])for q in b["points"])))
        def stat(R):
            if not R:return {}
            y=historical.scores(R);y["total"]=sum(y["scores"]);return y
        summary={}
        for r,A in outcomes.items():
            summary[r]=dict(all=stat(A),timing=live.census.timings(A) if A and "timing" in A[0]["points"][0] else None)
            for width in ("compact","lateral"):summary[r][width]=stat([g for g in A if g['points'][0]['card']['exposure']==width])
        report[stage]=dict(rows=rows,roles=summary,paired=compare(rows,stage),n_assigned=len(rows))
    _write(RESULT,dict(protocol_sha256=_hash(PLAN),model_sha256=_hash(F.TRAIN),**report))
    print("TT556",[(s,[(k,x['all'].get('median'),x['all'].get('total'))for k,x in r['roles'].items()])for s,r in report.items()],flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__);a.add_argument("stage",choices=("seal","sentinel","play","report"))
    a.add_argument("--core",type=int,default=0);a.add_argument("--part",type=int,default=0);a.add_argument("--parts",type=int,default=2)
    q=a.parse_args()
    if q.stage=="play":play(q.core,q.part,q.parts)
    elif q.stage=="sentinel":sentinel(q.core)
    else:globals()[q.stage]()
