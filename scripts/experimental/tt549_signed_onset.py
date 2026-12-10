"""Compare attained signed versus requested first-action labels in full physical streaks."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from statistics import median
from time import perf_counter, process_time
from unittest.mock import patch
import numpy as np
from scipy.spatial import cKDTree

from . import tt547_signed_innovation as E, tt537_dense_streaks as S
from . import tt537_streak_report as census, tt542_shutter_retention as old
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt462_streak_witness import native_stats, update_count
from .tt_rally_credit import rally_outcomes

ROOT=Path("artifacts/tt549_signed_onset")
PLAN=ROOT/"protocol.json";MODEL=ROOT/"onset-bank.npz";RESULT=ROOT/"results.json"
SEED=5492804;RESIDUE=2
ROLES=("stock","reference","signed")


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):
            raise ValueError("Changed onset fitting data or evaluation rules")
        return p
    E.seal()
    A=_read(E.ROOT/"label-isolation.json")
    grade=A["results"]["late_first"]
    if not (grade["rms"][1]<grade["rms"][0] and grade["wrong"][1]<grade["wrong"][0]
            and grade["n_release_improved"]>=8):
        raise ValueError("Label-only competence screen did not pass")
    pool,raw=S.match.measured();_,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    G=S.C.NEAR.source.G
    files=set(G.manifests(before=549))
    for d in ROOT.parent.glob("tt[45][0-9][0-9]_*"):
        if d==ROOT:continue
        for key in ("**/protocol.json","*plan.json","*allocation*.json","*starts.json",
                    "**/streak-*.json.gz","**/stream-*.json.gz","**/fresh-*-stock.json.gz"):
            files.update(d.glob(key))
    def reserve(d):
        if isinstance(d,list):
            for value in d:
                if isinstance(value,(dict,list)):reserve(value)
        if not isinstance(d,dict):return
        for key,v in d.items():
            if key in ("continuation_ids","reserved_ids","continuation") and isinstance(v,list) and len(v)<=256:
                deny.update(i for i in v if isinstance(i,int))
            elif isinstance(v,(dict,list)):
                reserve(v)
    for f in sorted(files):
        # Reused all-record universes (>256) are not realized reserves. Actual
        # played serves, including old continuations, are separately excluded below.
        q=_read(f);reserve(q)
        for r in G.fresh.records(q):
            i=r.get("id",r.get("release"))
            if isinstance(i,int):deny.add(i)
            seeds.update(r[k] for k in ("seed","reply_seed") if isinstance(r.get(k),int))
    def fingerprint(n):return digest_json({k:v for k,v in pool.rotate(raw[n]).items() if k!="id"})
    seen={fingerprint(i) for i in deny if i in raw}
    rng=np.random.default_rng(SEED)
    ids=[]
    for q in rng.permutation(sorted(j for j in pool.eligible(raw,deny,limits) if j%16==RESIDUE)):
        i=int(q);h=fingerprint(i)
        if h in seen:continue
        seen.add(h);ids.append(i)
        if len(ids)==18:break
    if len(ids)!=18:raise ValueError(f"Insufficient distinct measured starts and genuine reserves in residue {RESIDUE}: {len(ids)}/18")
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(s);return s
    cards=[dict(pool.card(i,"full",j,seed()),index=j,opening="random",profile="reach",
                exposure=("compact","lateral")[j%2],reply_seed=seed()) for j,i in enumerate(ids[:6])]
    fresh=dict(assessment=cards,shots={str(c['id']):pool.rotate(raw[c['id']]) for c in cards},
        continuation_ids=ids[6:],seed=SEED,signatures={str(i):fingerprint(i) for i in ids})
    # Highest previous complete score per width with a playable initial point in the sealed retention panel.
    orig=_read(old.ORIGIN);retained=[]
    for width in ("compact","lateral"):
        B=[(i,_read(old.stock(i))) for i,c in enumerate(orig['assessment']) if c['exposure']==width]
        B=[(i,d) for i,d in B if d['complete'] and d['points'][0]['counted_times']]
        i,d=max(B,key=lambda q:(q[1]['returns'],-q[0]))
        retained.append(dict(index=i,id=orig['assessment'][i]['id'],width=width,stock=str(old.stock(i)),returns=d['returns']))
    sources=[E.PLAN,E.RESULT,E.ROOT/"label-isolation.json",old.ORIGIN,Path(__file__),
        Path(E.__file__),Path(S.__file__),Path(S.C.NEAR.local.partner.__file__),S.V.CAM_CHECKPOINT,
        *[Path(r['stock']) for r in retained]]
    p=dict(schema="tt549-signed-versus-reference-onset",seed=SEED,raw_residue=RESIDUE,decks=dict(fresh=fresh),
        retained=retained,pins={str(f):_hash(f) for f in sources},registry_files_checked=len(files),
        treatment="Three arms use the original TT503 optical cadence, opponent and direct control. On each causally observed phase zero, use either the original stock TT503, a new head fit to actually paid requested-reference labels, or the identically fitted head on actually issued physically bounded residuals. All roles use unchanged TT503 at phase 1–4 and outside a decision. Real current q/ref and previous camera history remain causal. No teacher, search, replay trajectory, ref target sequence or hidden state at deployment.",
        analysis="All six prospectively assigned measured starts run to a complete win-carry streak. Preserve assigned width, no-feed, every narrower/wider result, and actual paired opening/paid/powered changes. Compare two known strong earlier stock streaks, strongest complete first-playable point per width, as explicitly retrospective retention, not new starts. Meaningful result requires improved typical fresh streak vs both controls, no extra zero plays or previously paid opening losses, and maintained strong prior skills. Full scores include legitimate winning near returns even without far answers. This small panel is mechanistic, not population qualification. No further sweep.")
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p


def fit():
    p=seal()
    f=E.data(E.seal());j=f["train"]&(f["phase"]==0)
    np.savez_compressed(MODEL,key=f['key'][j],reference=f['D'][j],signed=f['r'][j])
    _write(ROOT/"fitting-receipt.json",dict(clocks=int(j.sum()),rows_by_teacher_release=np.bincount(f['group'][j],minlength=12).tolist(),
        model_sha256=_hash(MODEL),protocol_sha256=_hash(PLAN),parents=p["pins"]))


@lru_cache(maxsize=1)
def model():
    with np.load(MODEL) as z:
        K=z["key"];return K,cKDTree(K),{r:z[r] for r in ("reference","signed")}


class Player(E.stock.Player):
    def __init__(self,role):
        super().__init__("phased")
        self.label=role;self.t=0;self.onsets=[];self.fallback=0
        self.new=model() if role!="stock" else None

    def command(self,x,q,ref,stride,lo,hi):
        at=process_time()
        raw=self.observed.base(x,q)
        key=self.observed.key(x,q,ref,raw)
        target,age,_=self.prior.observe(x,q,raw)
        if age>=0:
            self.tree,self.keys,self.targets=self.heads[age]
            prev=target.copy();prev[:5]+=self.adjustment(key)
        else:prev=target
        stock=E.limit_target(prev,ref,stride,lo,hi)
        result=stock
        if age==0:
            if self.label!="stock":
                K,tree,B=self.new
                delta=E.local(key,K,tree,B[self.label])[0]
                if self.label=="reference":
                    target[:5]+=delta
                    result=E.limit_target(target,ref,stride,lo,hi)
                else:
                    result=E.limit_target(target,ref,stride,lo,hi)
                    result[:5]=E.limit_signed(result[:5]+delta,ref[:5],stride[:5],lo[:5],hi[:5])
            self.onsets.append(dict(t=self.t,stock=stock.tolist(),issued=result.tolist(),
                               max_delta=float(np.max(abs(result-stock)))))
        else:self.fallback+=1
        self.t+=1;self.calls+=1;self.cpu+=process_time()-at
        return result


def point(card,shot,role,ordinal,opening,*,fixed=None):
    a,res=S.M.WORLD[0];camera,rig,stride,lo,hi=res
    calibration=np.asarray(_read(E.CALIBRATION)["rows"][0]["record"]["calibration"])
    if not np.array_equal(calibration,np.asarray([stride,lo,hi])):raise ValueError("Actuator calibration changed")
    a.launch(shot,card=card);a.partner.reset(seed=card["seed"])
    optical=S.V.Interleaved(rig,a.control_dt,False)
    actor=Player(role);shadow=E.stock.Player("phased") if fixed is not None else None
    ref=np.asarray(_read(S.C.NEAR.source.PLAN)["ready"]).copy()
    actions=[];timings=[];wall,cpu=perf_counter(),process_time()
    with patch.object(S.M.C.core,"draw",S.C.plan.DRAW),S.C.NEAR.local.partner.enabled([]):
        for t in range(a.max_steps):
            cb,wb=process_time(),perf_counter()
            q=a.joints.copy()
            _,x,_,_,_=optical.step(t,camera,q)
            u=actor.command(x,q,ref,stride,lo,hi)
            if fixed is not None:
                orig=shadow.command(x,q,ref,stride,lo,hi)
                chosen=np.asarray(fixed["actions"][t])
                if not np.array_equal(orig,chosen):raise ValueError("Original optical/native stock sentinel differs")
                phase0=bool(actor.onsets and actor.onsets[-1]["t"]==t)
                if not phase0 and not np.array_equal(u,orig):raise ValueError("Learner modifies a non-onset move at the same real state")
            else:chosen=u
            read_cpu,read_wall=process_time()-cb,perf_counter()-wb
            _,_,done,cap,_=a.exchange(chosen,S.MP.FAR_COMMAND)
            ref=np.clip(ref+stride*chosen,lo,hi)
            actions.append(chosen.tolist())
            timings.append([process_time()-cb,perf_counter()-wb,read_cpu,read_wall])
            if done or cap:break
    st=native_stats(a.events,truncated=bool(cap));native=update_count(opening,st)
    if native['reason']=="timeout":
        result=dict(opening_count=opening,closing_count=None,counted_times=st["near_score_times"],
                    offers=st['far'],reason="timeout",terminal=st["official_terminal"])
    else:
        tally=S.match.PointCounter(opening);tally.observe(a.events);result=tally.finish()
        if native['closing']!=result['closing_count'] or native['reason']!=result['reason']:
            raise ValueError("Native grading disagrees")
    pl=a.point_placements()
    if any(list(S.C.plan.DRAW(card,e["leg"]))!=e["target"] for e in pl["requested"]):
        raise ValueError("Changed opponent lottery")
    if fixed is not None:
        for z,k in ((actions,"actions"),(a.events,"events"),(pl,"placements")):
            if digest_json(z)!=digest_json(fixed[k]):raise ValueError("Exact stock native replay changed")
    return S.C.servo.util.normalize(dict(point_index=ordinal,card=card,shot=shot,actions=actions,events=a.events,
        placements=pl,onsets=actor.onsets,non_onset_stock_commands=actor.fallback,timing=timings,
        captures=dict(optical.count),physical_s=float(a.data.time),command_cpu_s=actor.cpu,
        point_cpu_s=process_time()-cpu,point_wall_s=perf_counter()-wall,**result))


def dest(stage,i,role):return ROOT/f"{stage}-{i:02d}-{role}.json.gz"


def play(core):
    p=seal();m=_read(ROOT/"fitting-receipt.json")
    if (m["model_sha256"],m["protocol_sha256"])!=(_hash(MODEL),_hash(PLAN)):
        raise ValueError("Different model checkpoint")
    S.C.worker([core])
    aud=ROOT/"fixed-scope.json"
    if not aud.exists():
        sentinel=_read(old.stock(0))["points"][0];short=[]
        for r in ROLES[1:]:
            x=point(sentinel['card'],sentinel['shot'],r,0,0,fixed=sentinel)
            short.append(dict(role=r,matched_total_clocks=len(x['actions']),onset_clocks=len(x['onsets']),
                exact_non_onset=x['non_onset_stock_commands'],changed_onset=sum(k['max_delta']>.025 for k in x['onsets'])))
        _write(aud,dict(protocol_sha256=_hash(PLAN),id=sentinel["card"]["id"],source_sha256=_hash(old.stock(0)),
            signed_control_and_native_parity=True,roles=short))
    for stage,d in (("fresh",p["decks"]["fresh"]),("retained",_read(old.ORIGIN))):
        for i in (range(6) if stage=="fresh" else [c["index"] for c in p["retained"]]):
            roles=ROLES[i%3:]+ROLES[:i%3] if stage=="fresh" else ROLES[1:]
            for role in roles:
                f=dest(stage,i,role)
                r=_read(f) if f.exists() else dict(stage=stage,index=i,role=role,protocol_sha256=_hash(PLAN),
                        model_sha256=_hash(MODEL),points=[],complete=False,returns=0)
                if (r['protocol_sha256'],r['model_sha256'])!=(_hash(PLAN),_hash(MODEL)):
                    raise ValueError("Different checkpoint or roster")
                if r["points"] and r["points"][-1]["reason"]=="timeout":
                    raise ValueError("Assigned unresolved physical run kept")
                S.match.verify_stream(r,d,i)
                while not r["complete"]:
                    j=len(r["points"]);card,shot=S.match.serve(d,i,j)
                    q=point(card,shot,role,j,r["returns"])
                    r["points"].append(q);r.update(complete=q['reason']=='arm_fault',returns=q['closing_count'])
                    _write(f,r)
                    if q["reason"]=="timeout":raise ValueError("Actual timeout preserved")
                    S.match.verify_stream(r,d,i)
                print("TT549",stage,role,d["assessment"][i]["id"],r["returns"],flush=True)


def match_pair(a,b):
    hits=[];first_playable=None
    aa=next((i for i,q in enumerate(a['points']) if q['offers']),None)
    bb=next((i for i,q in enumerate(b['points']) if q['offers']),None)
    for j,(p,q) in enumerate(zip(a['points'],b['points'])):
        if (p["card"],p["shot"])!=(q["card"],q["shot"]):raise ValueError("Changed normal service sequence")
        event=[rally_outcomes(w['events']) for w in (p,q)]
        changed=next((i for i,(x,y) in enumerate(zip(p['actions'],q['actions'])) if x!=y),None)
        cutoff=1e9 if changed is None else changed/60.+1.e-9
        if [x for x in p['events']if x['time']<=cutoff]!=[x for x in q['events']if x['time']<=cutoff]:
            raise ValueError("Physical divergence before action divergence")
        for i,(x,y) in enumerate(zip(p['placements']['delivered'],q['placements']['delivered'])):
            hashA,hashB=[S.V.T.origin.arrival(w['events'],z) for w,z in ((p,x),(q,y))]
            exact=hashA==hashB
            t=x['far_contact']['step']+1
            exact_prefix=exact and p['actions'][:t]==q['actions'][:t]
            result=dict(point=j,receipt=i+1,exact_flight=exact,exact_signed_prefix=exact_prefix,
                legal=[u[i]['legal']for u in event],answered=[u[i]['powered']for u in event],
                touch=[z['near_contact'] is not None for z in (x,y)],
                next_legal=[u[i+1]['legal'] if i+1<len(u) else None for u in event])
            if i==0 and aa==bb==j:first_playable=result
            if exact_prefix:hits.append(result)
    return dict(first_playable=first_playable,exact_receipts=hits,paired_delta=b['returns']-a['returns'])


def report():
    p=seal();out={}
    for stage,ids in (('fresh',list(range(6))),('retained',[c['index'] for c in p['retained']])):
        B={}
        for r in ROLES:
            B[r]=[_read(old.stock(i) if stage=="retained" and r=="stock" else dest(stage,i,r)) for i in ids]
            if not all(q['complete'] for q in B[r]):raise ValueError("Cannot grade a partial stream")
        results=[dict(id=B['stock'][j]['points'][0]['card']['id'],width=B['stock'][j]['points'][0]['card']['exposure'],
            scores={r:B[r][j]['returns'] for r in ROLES},
            pairs={r:match_pair(B['stock'][j],B[r][j]) for r in ROLES[1:]},
            onset_counts={r:[sum(len(q.get('onsets',[]))for q in B[r][j]['points']),
                sum(x['max_delta']>.025 for q in B[r][j]['points']for x in q.get('onsets',[]))]for r in ROLES[1:]})
            for j in range(len(ids))]
        def stat(a):
            z=census.scores(a)
            z['total']=sum(z['scores'])
            return z
        out[stage]=dict(rows=results,roles={r:dict(all=stat(B[r]),compact=stat(B[r][::2]),lateral=stat(B[r][1::2]),
            timing=census.timings(B[r]) if stage=="fresh" or r!="stock" else None) for r in ROLES})
    full=dict(protocol_sha256=_hash(PLAN),model_sha256=_hash(MODEL),stages=out)
    _write(RESULT,full)
    print('TT549 fresh',[(r,out['fresh']['roles'][r]['all']['median'],out['fresh']['roles'][r]['all']['total']) for r in ROLES],flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("stage",choices=("seal","fit","play","report"));p.add_argument("--core",type=int,default=0)
    a=p.parse_args()
    if a.stage=="play":play(a.core)
    else:globals()[a.stage]()
