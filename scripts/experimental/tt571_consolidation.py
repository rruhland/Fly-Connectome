"""Consolidate actually enacted TT571 response modes, then grade complete unseen games."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt571_actuated_course as A
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=A.ROOT;MODEL=ROOT/'consolidated.json';REPORT=ROOT/'physical-acquisition.json';RESULT=ROOT/'frozen-results.json'
EXAM=ROOT/'frozen-protocol.json'
ROLES=('tt553','chronological','balanced')
REV=0.40
RIDGE=1.1
ADV=.075


def outcome(z):return z['target'] if z and z['scorable'] else None


def qualified(z):
    o=outcome(z)
    return bool(o and o['legal'] and o['powered'] and o['next_legal'] is not None)


def grade(a,b):
    x,y=outcome(a),outcome(b)
    if not x or not y:return None
    if x['legal']!=y['legal']:return float(y['legal'])-float(x['legal'])
    if qualified(a) and qualified(b):return REV*(float(y['next_legal'])-float(x['next_legal']))
    # Legal winners get full outcome; when the other paddle never offered the
    # next ball neither participant receives an invented following fault.
    return 0.


def direct_anchor(data):
    s=data['target']
    return None if s is None or not data['scorable'] else float(s['legal'])+(REV*float(s['next_legal']) if qualified(data) else 0.)


def actual_net(q,leg):
    placed=q['placements']['delivered']
    b=placed[leg];v=b.get('near_contact')
    if not v:return False
    t0=v['time'];t1=placed[leg+1]['far_contact']['time'] if leg+1<len(placed) else float('inf')
    return any(t0<=e['time']<t1 and (e['kind'] in ('net','net_contact','net_touch') or
         e.get('collider') in ('net','table_net') or e.get('geom') in ('net','table_net')) for e in q['events'])


def enroll_values(p):
    results=[]
    for c in p['acquisition']:
        trials={a:_read(A.fpath(c,a))for a in A.MODES}
        for t in trials.values():
            if t['protocol']!=_hash(A.PLAN) or t['case']!=c['id']:raise ValueError('Wrong actuated acquisition root')
        if trials['zero'].get('cut') and any(z['cut']!=trials['zero']['cut'] for z in trials.values()):
            raise ValueError('Different actual observable first action opportunity')
        base=trials['zero'];net=actual_net(A.grade_record(c['origin'],c['point']),c['leg'])
        v=dict(id=c['id'],index=c['index'],group=c['group'],width=c['width'],leg=c['leg'],
               archived=c['archived'],archived_actual_net=net,from_policy=c['origin_role'],
               cue=None if not base.get('cut') else base['cut']['feature'],responses={},
               base_cpu_and_native=[round(base.get('cpu_s',0.),5),len(base.get('actual_suffix',[]))])
        v['stock']=dict(outcome=outcome(base),departure=base.get('departure'),anchor=direct_anchor(base))
        for a in A.MODES[1:]:
            z=trials[a];extra=[(base,z)]
            for k in range(1,len(c['futures'])+1):
                f,g=A.fpath(c,'zero',k),A.fpath(c,a,k)
                if f.exists() and g.exists():extra.append((_read(f),_read(g)))
            gains=[grade(x,y) for x,y in extra];ok=[x for x in gains if x is not None]
            v['responses'][a]=dict(outcome=outcome(z),departure=z.get('departure'),anchor=direct_anchor(z),
                value=None if not ok else float(np.mean(ok)),continuations=[dict(zero=outcome(x),treatment=outcome(y),signed=value)
                    for (x,y),value in zip(extra,gains,strict=True)],
                material=sum(x['change']>=.025 for x in z.get('public_suffix',[])),cpu=z.get('cpu_s',0.))
        results.append(v)
    return results


def ridge(rows,y):
    X=np.asarray(rows);Y=np.asarray(y);Q=np.eye(X.shape[1])*RIDGE;Q[0,0]=.4
    return dict(gram=(Q+X.T@X).tolist(),moment=(X.T@Y).tolist(),beta=np.linalg.solve(Q+X.T@X,X.T@Y).tolist(),
                count=len(X),features=X.tolist())


def fit_data(rows):
    passes={};fields={}
    for a in A.MODES:
        y=lambda r: r['stock']['anchor'] if a=='zero' else r['responses'][a]['anchor']
        use=[r for r in rows if r['cue'] is not None and y(r) is not None]
        if not use:raise ValueError('No physical reference for arm-conditioned utility')
        fields[a]=ridge([r['cue'] for r in use],[y(r) for r in use])
        if a=='zero':continue
        u=[r for r in rows if r['cue'] is not None and r['responses'][a]['value'] is not None]
        if not u:raise ValueError('No paired evidence from enacted student modes')
        passes[a]=ridge([r['cue'] for r in u],[r['responses'][a]['value'] for r in u])
    return dict(gain=passes,absolute=fields)


def fit():
    p=A.check();rows=enroll_values(p);gain=[];rescue=[];old_harm=[]
    for a in rows:
        base=a['stock']['outcome'];b=list(a['responses'].values())
        if any(v['value'] is not None and v['value']>0. for v in b):gain.append(a['id'])
        if base and not base['legal'] and any(v['outcome'] and v['outcome']['powered'] for v in b):rescue.append((a['id'],a['width']))
        if base and base['legal'] and any(v['outcome'] and not v['outcome']['legal'] for v in b):old_harm.append(a['id'])
    admit=len(gain)>=4 and len(rescue)>=3 and {w for _,w in rescue}==set(A.WIDTHS)
    summary=dict(release_count=len(rows),actual_improvements=gain,recovered_powered=rescue,
                 protected_current_harm=old_harm,advance=admit,
                 native_net_in_balanced_own_half=sum(r['group']=='balanced' and r['archived']=='net' and r['archived_actual_net'] for r in rows))
    z=dict(protocol=_hash(A.PLAN),summary=summary,rows=rows)
    _write(REPORT,z)
    m=dict(protocol=_hash(A.PLAN),physical=_hash(REPORT),advance=admit,groups={})
    if admit:
        for g in ROLES[1:]:m['groups'][g]=fit_data([r for r in rows if r['group']==g])
    _write(MODEL,m);print('TT571 actual acquisition',summary,flush=True)


def seal():
    p=A.check();m=_read(MODEL)
    if not m['advance'] or m['protocol']!=_hash(A.PLAN):raise ValueError('No direct physical acquisition headroom')
    if EXAM.exists():return check()
    q=dict(schema='tt571-teacher-free-frozen-primary-chronological-vs-balanced',acquisition=_hash(A.PLAN),fit=_hash(MODEL),
        pins={str(x):_hash(x)for x in (Path(__file__),A.PLAN,MODEL,REPORT,A.skill.MODEL,Path(A.skill.__file__))},
        entrant='The same prior TT553 plus exactly actuated student modes. One conditional choice per real receive '
                'from public current optical/body state. Fixed ridge gain against actual common physical zero; '
                'unsupported state and no positive learned gain fall back to zero. No teacher, selected release ID, '
                'native contact, future score or event phase.',
        criterion='Primary balanced vs chronology on 24 assigned full streaks, also unchanged TT553. Advance '
                  'to single-stream online only if balanced has at least half a return higher median than both '
                  'controls, no more missed playable openings than TT553, and keeps both width medians and paid '
                  'openings on the 12 wholly played old known controls. Score totals, pairs and powered answers '
                  'factual whatever the classification. Actual lineages vary after changed play.')
    _write(EXAM,q);return q


def check():
    p=_read(EXAM)
    if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Changed frozen phase or exact earned source')
    return p


class Policy:
    def __init__(self,model):
        self.model=model
        self.armed=True;self.past=None;self.current='zero';self.windows=[];self.tick=0
        self.base=A.skill.P.Player('learned');self.clock=A.phase_player() if model else None
        self.physics=_read(A.skill.MODEL);self.extra_cpu=0.;self.changed=0

    @property
    def onsets(self):return self.base.onsets
    @property
    def fallback(self):return self.base.fallback
    @property
    def cpu(self):return self.base.cpu+self.extra_cpu

    def select(self,f):
        z={}
        for m,g in self.model['gain'].items():
            X=np.asarray(g['features']);dist=float(np.sqrt(np.mean((X-f)**2,axis=1)).min())
            z[m]=float(np.asarray(g['beta'])@f) if dist<=.54 else -1.
        k=max(z,key=z.get)
        return (k if z[k]>ADV else 'zero'),z

    def command(self,x,q,ref,stride,lo,hi):
        u=self.base.command(x,q,ref,stride,lo,hi)
        if self.model is None:return u
        t=process_time();self.clock.command(x,q,ref,stride,lo,hi)
        if x is not None and x[4]>.85:self.armed=True;self.current='zero'
        if self.armed and x is not None and x[4]<-.85 and -1.63<x[1]<-.48 and self.clock.prior.age==0:
            f=A.public_feature(x,q,ref,u,q if self.past is None else self.past)
            self.current,v=self.select(f);self.armed=False
            self.windows.append(dict(t=self.tick,mode=self.current,feature=f.tolist(),predicted_gain=v))
        v=u if self.current=='zero' else A.skill.direct(self.physics[self.current],x,q,ref,stride,lo,hi,u,q if self.past is None else self.past)
        self.past=q.copy();self.tick+=1;self.changed+=int(max(abs(u-v))>=.025);self.extra_cpu+=process_time()-t
        return v


def episode(c,shot,n,count,actor):
    with (A.roi.installed(enabled=True) as sensors,
          patch.object(A.roster.H.live,'Player',lambda _:actor)):
        row=A.roster.H.live.point(c,shot,'learned',n,count)
    row.update(roi_counts=dict(sensors[0].camera.count),windows=actor.windows,changed=actor.changed)
    return row


def context(p,stage,i):
    if stage=='fresh':return p['deck']['fresh'],i,p['deck']['fresh']['assessment'][i]['id']
    a=p['retention'][i];return p['retention_origins'][a['key']],a['original_index'],a['id']


def dest(stage,i,r):return ROOT/f'frozen-{stage}-{i:02}-{r}.json.gz'


def play(core,part,parts):
    p=A.check();q=check();m=_read(MODEL);A.S.C.worker([core]);finger=_hash(EXAM)
    for stage,n in (('fresh',24),('retention',12)):
        for i in range(n):
            if (i//2)%parts!=part:continue
            d,k,release=context(p,stage,i);j=i%len(ROLES)
            for role in (*ROLES[j:],*ROLES[:j]):
                f=dest(stage,i,role);z=_read(f) if f.exists() else dict(stage=stage,i=i,role=role,protocol=finger,points=[],returns=0,complete=False)
                if z['protocol']!=finger:raise ValueError('Different frozen prospective full game')
                if z.get('censored'):continue
                A.S.match.verify_stream(z,d,k)
                while not z['complete']:
                    j=len(z['points']);c,shot=A.S.match.serve(d,k,j)
                    a=episode(c,shot,j,z['returns'],Policy(m['groups'].get(role)));z['points'].append(a)
                    if a['reason']=='timeout':z['censored']=True;_write(f,z);break
                    z.update(returns=a['closing_count'],complete=a['reason']=='arm_fault')
                    A.S.match.verify_stream(z,d,k);_write(f,z)
                if stage=='retention' and role=='tt553' and z['complete']:
                    old=_read(Path(p['retention'][i]['source']))
                    if any(digest_json([y[c]for y in z['points']])!=digest_json([y[c]for y in old['points']])for c in ('actions','events','placements')):
                        raise ValueError(f'Previously paid TT553 source {release} does not repeat')
                print('TT571 frozen',stage,i,release,role,z['returns'],z['complete'],
                      sum(x['changed']for x in z['points']),flush=True)


def stats(rows,r):
    q=[x['out'][r]for x in rows];v=[x['score']for x in q if x['score'] is not None]
    return dict(scores=v,n=len(v),total=sum(v),median=None if not v else median(v),zeros=v.count(0),
                opening_faults=sum(x['opening'] is False for x in q),best=max(v,default=0),
                max_unbroken=max(x['unbroken']for x in q),powered=sum(x['powered']for x in q),
                ge5=sum(x>=5 for x in v),ge30=sum(x>=30 for x in v),ge100=sum(x>=100 for x in v))


def report():
    p=A.check();q=check();data={}
    for stage,n in (('fresh',24),('retention',12)):
        rows=[]
        for i in range(n):
            d,k,r=context(p,stage,i);v={a:_read(dest(stage,i,a))for a in ROLES};u={}
            for a,z in v.items():
                if z['complete']:A.S.match.verify_stream(z,d,k)
                elif not z.get('censored'):raise ValueError('Physical course still in flight')
                w=[e for x in z['points']for e in rally_outcomes(x['events'])]
                u[a]=dict(score=z['returns']if z['complete']else None,opening=None if not w else w[0]['legal'],
                          powered=sum(e['powered']for e in w),unbroken=max(len(a['counted_times'])for a in z['points']),
                          chosen=dict(Counter(t['mode']for q in z['points'] for t in q['windows'])))
            pair={r:A.roster.H.live.match_pair(v['tt553'],v[r])for r in ROLES[1:] if v[r]['complete'] and v['tt553']['complete']}
            rows.append(dict(id=r,index=i,width=d['assessment'][k]['exposure'],out=u,paired=pair))
        data[stage]=dict(rows=rows,all={r:stats(rows,r)for r in ROLES},widths={w:{r:stats([q for q in rows if q['width']==w],r)for r in ROLES}for w in A.WIDTHS})
    f=data['fresh']['all'];o=data['retention'];positive=(f['balanced']['median']>=max(f['tt553']['median'],f['chronological']['median'])+.5
        and f['balanced']['opening_faults']<=f['tt553']['opening_faults'] and all(v['n']==24 for v in f.values()))
    protects=o['all']['balanced']['opening_faults']<=o['all']['tt553']['opening_faults'] and all(
        o['widths'][w]['balanced']['median']>=o['widths'][w]['tt553']['median']for w in A.WIDTHS)
    _write(RESULT,dict(protocol=_hash(EXAM),primary='balanced minus chronological',online_qualified=positive and protects,**data))
    print('TT571 frozen exam',positive and protects,{k:v['all']for k,v in data.items()},flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('task',choices=('fit','seal','play','report'))
    a.add_argument('--core',type=int,default=3);a.add_argument('--part',type=int,default=0);a.add_argument('--parts',type=int,default=3)
    q=a.parse_args()
    if q.task=='play':play(q.core,q.part,q.parts)
    else:globals()[q.task]()
