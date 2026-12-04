"""Acquire real handoff-time contrasts and test whether a causal rule is identifiable."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt493_handoff_window as t
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

RULE=t.ROOT/'decision-protocol.json';CUT=t.ROOT/'scheduled-cues.json';MODEL=t.ROOT/'decision.json';RESULT=t.ROOT/'window-results.json'


def seal():
    t.seal();pins={str(k):_hash(k) for k in (Path(__file__),t.PLAN)}
    if RULE.exists():
        p=_read(RULE)
        if p['pins']!=pins:raise ValueError('Different planned comparison or phase rule')
        return p
    p=dict(pins=pins,case_enrollment='Use up to three actual failed receipts and two paid controls per width, distinct releases overall. '
                    'Both stages must be seen on the same public approach. Give priority to one later actual fault per width and later '
                    'paid controls, then fixed seed hash. Keep no-cue and missing physical feeds. Baseline risk fit uses every ordinary observed '
                    'reception in the full assigned points, not these deficit-enriched trial slots.',
           physics='Run every observed-stage signed alternative, same actual incoming and prior controls. If fewer than two distinct new '
                   'legal-plus-powered receipts, only run early alternatives on at most four independently selected missed cases '
                   '(two per width), then stop. Do not hand-select a phase or replay other easy candidates. All arms finish the entire point.',
           learning='If actual later authority supports distinct rescues, compare the preassigned early and observed causal risk heads against '
                    'a leave-one-release-out prevalence reference, and learn action-specific comparative gain, not cue nearest-neighbor routing. '
                    'Unchanged policy acts through the measured readiness window. The delayed action can execute only if predicted late beneficial '
                    'and the empirical model predicts the original is at risk. A discarded winning reply is not the same as no score.',
           ask='Before opening the 16 independent full streaks, a release-grouped out-of-fit score must choose two distinct new legal '
               'powered receipts and lose none of the actual otherwise-paid controls. The observed risk Brier needs to beat its release-excluded '
               'frequency comparator. Report preservation, continuation and no-feed separately from changed actions.')
    _write(RULE,p);return p


def game(r):return r['row']['record']


def cues(r):
    g=game(r);D=g['placements']['delivered'];A=rally_outcomes(g['events']);P=g['cues'];n=len(g['actions']);
    if len(D)!=len(A):raise ValueError('Native cue labels do not match actual received balls')
    out=[]
    for j,(a,z) in enumerate(zip(D,A,strict=True)):
        start=a['far_contact']['time']*60.;stop=D[j+1]['far_contact']['time']*60. if j+1<len(D) else n;
        C={k:next((x for x in P if x['stage']==k and start<=x['tick']<stop),None) for k in (t.EARLY,t.LATE)}
        if all(x is not None for x in C.values()) and C[t.EARLY]['n']!=C[t.LATE]['n']:C[t.LATE]=None
        if z['reward'] is None:raise ValueError('Missing completed public score')
        out.append(dict(id=r['card']['id'],width=r['card']['exposure'],leg=j,pay=z['legal'],powered=z['powered'],
                        touched=a['near_contact'] is not None,arrived=t.p.raw.source.direct.lesson.prior.arrival(g['events'],a),
                        cue=C,actual_touched_s=a['near_contact']['time'] if a['near_contact'] is not None else None))
    return out


def enroll():
    seal();d=_read(t.BASE)
    if len(d['rows'])!=t.N['practice']:raise ValueError('All new unmodified practice points must settle')
    if CUT.exists():
        p=_read(CUT)
        if p['base']!=_hash(t.BASE):raise ValueError('Changed already played roll-ins')
        return p
    rows=[q for r in d['rows'] for q in cues(r)];pairs=[x for x in rows if all(x['cue'].values())];picks=[];used=set();
    rank=lambda x:digest_json([t.SEED,x['id'],x['leg']]);
    for status in (False,True):
        for width in ('compact','lateral'):
            C=[q for q in pairs if q['width']==width and q['pay']==status];
            C.sort(key=lambda z:(not bool(z['leg']),rank(z))); n=0
            for q in C:
                if q['id'] in used:continue
                used.add(q['id']);picks.append(q);n+=1
                if n==(3 if not status else 2):break
    cheap=[]
    for width in ('compact','lateral'):
        cheap.extend(sorted([q['id'] for q in picks if not q['pay'] and q['width']==width],key=lambda i:digest_json([t.SEED+41,i]))[:2])
    p=dict(base=_hash(t.BASE),early_discriminator=cheap,ordinary_cues=rows,picks=picks,
           enrollment=dict(Counter(('paid' if q['pay'] else 'missed')+'/'+q['width'] for q in picks)),
           missing_opening=[dict(id=r['card']['id'],reason='no_playable_feed') for r in d['rows'] if not game(r)['placements']['delivered']])
    _write(CUT,p);print('TT493 actual pairing',len(rows),len(pairs),p['enrollment'],[(q['id'],q['leg']) for q in picks],flush=True);return p


def collect(stage,subset,cores):
    D=t.seal()['rounds']['practice'];by={x['id']:x for x in D['assessment']};a=[];
    for q in subset:
        i=q['id'];n=q['cue'][stage]['n'];
        for j,o in enumerate(t.OPTIONS):a.append((f'{i}/{j}',by[i],D['shots'][str(i)],(n,stage,o)))
    return t.batch(t.ROOT/f'{stage}-trials.json.gz',a,cores,digest_json([stage,subset]))


def bridge(a,b,q,stage):
    i=q['leg'];D=b['placements']['delivered'];T=q['cue'][stage];n=T['n'];j=T['tick'];
    if b['actions'][:j]!=a['actions'][:j] or len(D)<=i or t.p.raw.source.direct.lesson.prior.arrival(b['events'],D[i])!=q['arrived']:
        raise ValueError('Native approach or actual incoming ball changed before chosen handoff')
    v=next(z for z in b['cues'] if z['stage']==stage and z['n']==n)
    if v!=T:raise ValueError('Intervention is not at the actual public matched pose')
    os,ns=map(rally_outcomes,(a['events'],b['events']));
    if os[:i]!=ns[:i] or any(x['reward'] is None for x in [*os,*ns]):raise ValueError('Changed earlier legal score or unresolved point')
    motion=b['adjustment'];
    if any(z['n']!=n for z in motion):raise ValueError('Actual intervention unexpectedly spilled into later receipts')
    ct=D[i]['near_contact'];f0=q['actual_touched_s'];f1=None if not ct else ct['time'];mt=max((max(map(abs,x['delta'])) for x in motion),default=0.);
    P,Q=a['public_demonstration'],b['public_demonstration'];
    board,_=t.p.body.body();observed=[]
    for h in (3,6):
        k=j+h
        if k<min(len(P),len(Q)) and all(x[k]['x'] is not None and x[k]['x'][4]<-.80 for x in (P,Q)):
            p0,p1=board.predict([P[k]['q'],Q[k]['q']]);observed.append(dict(clocks=h,body_separation_mm=float(1000.*np.linalg.norm(p1[:3]-p0[:3]))))
    return dict(pay=[os[i]['legal'],ns[i]['legal']],power=[os[i]['powered'],ns[i]['powered']],full=[sum(x['legal'] for x in os),sum(x['legal'] for x in ns)],
                winner=ns[i]['won_on_return'],actual_command_max=mt,physical_touched=[q['touched'],bool(ct)],
                actual_touches_from_cue=[None if k is None else 60.*k-j for k in (f0,f1)],
                before_material=None if not motion else motion[0]['tick']-j,observed_body=observed,decision=T)


def audit(doc,subset,p,stage):
    score=Counter();by={r['key']:game(r) for r in doc['rows']};D={r['card']['id']:game(r) for r in _read(t.BASE)['rows']};
    rows=[];wins=set();faults=set()
    for q in subset:
        i=q['id'];e=[]
        for j in range(len(t.OPTIONS)):
            a=bridge(D[i],by[f'{i}/{j}'],q,stage);v=a['pay'];s=a['power'];
            score.update(dict(trial=1,material=a['actual_command_max']>.085,old_touched=a['physical_touched'][0],
                              legal_gain=not v[0] and v[1],new_powered=not v[0] and s[1],old_power_lost=s[0] and not s[1],lost_legal=v[0] and not v[1]));
            if not v[0] and s[1]:wins.add(i)
            if v[0] and not v[1]:faults.add(i)
            e.append(a)
        rows.append(dict(case=q,branches=e))
    return dict(counts=dict(score),native_rows=rows,new_answered_release=sorted(wins),old_legal_lost_release=sorted(faults))


def pack(keys,mean=None):
    x=np.asarray(keys);a=np.zeros(x.shape[-1]) if mean is None else np.asarray(mean)
    return np.r_[.8,(x-a)/3.] if x.ndim==1 else np.column_stack((np.ones(len(x))*.8,(x-a)/3.))


def ridge(x,y,w,penalty=1.6):
    return np.linalg.solve(x.T@(w[:,None]*x)+np.eye(x.shape[1])*penalty,x.T@(w*y))


def classifier(X,Y,w):
    b=np.zeros(X.shape[1]);I=np.eye(len(b))*1.25;I[0,0]=.22
    for _ in range(12):
        z=1./(1.+np.exp(-np.clip(X@b,-12,12)));cur=w*z*(1.-z);
        b+=np.linalg.solve(X.T@(cur[:,None]*X)+I,X.T@(w*(Y-z))-I@b)
    return b


def fit(routine,effects,drop=None):
    z=[q for q in routine if q['id']!=drop and all(q['cue'].values())];G=Counter(q['id'] for q in z);y=np.array([not q['pay'] for q in z]);
    w=np.array([max(1.,G[q['id']]**.5)**-1 for q in z]);
    K={k:pack([q['cue'][k]['key'] for q in z]) for k in (t.EARLY,t.LATE)};
    alarms={k:classifier(X,y,w).tolist() for k,X in K.items()};v=[q for q in effects if q['case']['id']!=drop];
    if not v:return dict(prob=alarms,population=float(np.average(y,weights=w)),choices=[])
    a=pack([q['case']['cue'][t.LATE]['key'] for q in v]);f=[]
    for j in range(len(t.OPTIONS)):
        labels=[]
        for q in v:
            s=q['branches'][j];b,z0=s['pay'];tail=np.clip(s['full'][1]-s['full'][0],-3.,3.)
            labels.append((1.15 if not b and z0 else -1.7 if b and not z0 else 0.) + .12*tail)
        f.append(ridge(a,np.asarray(labels),np.ones(len(labels)),1.45).tolist())
    return dict(prob=alarms,population=float(np.average(y,weights=w)),choices=f)


class Decision:
    def __init__(self,fit):self.model=fit
    def probability(self,k,stage=t.LATE):
        if not self.model:return 0.
        return float(1./(1.+np.exp(-np.clip(pack(k)@self.model['prob'][stage],-12.,12.))))
    def index(self,k):
        if not self.model or not self.model['choices'] or self.probability(k)<.57:return None
        d=np.asarray(self.model['choices'])@pack(k);j=int(np.argmax(d));return j if d[j]>.11 else None
    def __call__(self,k):
        j=self.index(k);return None if j is None else np.asarray(t.OPTIONS[j])


def recognition(p,late):
    examples=p['ordinary_cues'];L=late['native_rows'] if late is not None else [];
    Q={r['id'] for r in examples if all(r['cue'].values())};
    if len(Q)<4:return dict(sufficient=False)
    Z={i:Decision(fit(examples,L,i)) for i in sorted(Q)};error=Counter();G=Counter();checked=[];picked=[];
    for c in (r for r in examples if all(r['cue'].values())):
        f0=Z[c['id']];expected=float(not c['pay']);d={s:f0.probability(np.array(c['cue'][s]['key']),s) for s in (t.EARLY,t.LATE)};d['prevalence']=f0.model['population'];
        G['rows']+=1;error.update({k:(v-expected)**2 for k,v in d.items()});checked.append(dict(id=c['id'],leg=c['leg'],actual_fault=expected,probabilities=d))
    for q in L:
        c=q['case'];j=Z[c['id']].index(np.asarray(c['cue'][t.LATE]['key']));
        if j is None:continue
        d=q['branches'][j];G.update(dict(asked=1,new_answered=not d['pay'][0] and d['power'][1],lost_legal=d['pay'][0] and not d['pay'][1]));
        picked.append(dict(id=c['id'],leg=c['leg'],option=j,pay=d['pay'],power=d['power']))
    e={k:float(v/G['rows']) for k,v in error.items()};
    score=dict(sufficient=True,counts=dict(G),brier=e,release_groups=len(Q),risk_by_actual=checked,release_excluded_choices=picked)
    if len(L)>=4 and G['new_answered']>=2 and not G['lost_legal'] and e[t.LATE]<e['prevalence']:
        package=fit(examples,L);package.update(plan=_hash(t.PLAN),rules=_hash(RULE));_write(MODEL,package);score['advance']=True
    else:score['advance']=False
    return score


def run(cores):
    seal();t.practice(cores);p=enroll();h=collect(t.LATE,p['picks'],cores);end=audit(h,p['picks'],p,t.LATE);
    enough=len(end['new_answered_release'])>=2
    first=p['picks'] if enough else [q for q in p['picks'] if q['id'] in p['early_discriminator']];
    e=collect(t.EARLY,first,cores);early=audit(e,first,p,t.EARLY);r=recognition(p,end if enough else None);
    z=dict(plan=_hash(t.PLAN),rules=_hash(RULE),cuts=_hash(CUT),late=end,early=early,recognition=r,final=bool(enough and r.get('advance')),
           physical_time_identified=enough,held_opened=False)
    _write(RESULT,z);print('TT493 actual window decisions',end['counts'],end['new_answered_release'],early['counts'],early['new_answered_release'],r.get('brier'),z['final'],flush=True);return z


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','course'));a.add_argument('--cores',nargs='+',type=int,default=[2,4]);b=a.parse_args();
    if b.stage=='seal':seal()
    else:run(b.cores)
