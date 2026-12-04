"""Learn a direct early-only control from mentor prefixes that the pupil actually finished."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt505_earned_prefix as t
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes


LOO=t.ROOT/'release-excluded-pupil.json.gz'
SUP=t.ROOT/'paid-public-windows.json'
SCORE=t.ROOT/'pupil-comparison.json'
HELD=t.ROOT/'held-complete-points.json.gz'
END=t.ROOT/'held-results.json'


def stage():
    s=_read(t.RESULT);key=_hash(t.RESULT);p=t.seal()
    basis=dict(schema='tt505-early-paid-release-separated-direct-readout',actual=key,code=_hash(Path(__file__)),protocol=_hash(t.PLAN),
               model='Local interpolation of the actually applied control minus the simultaneous TT487 command, '
                     'only from physical runs where the unassisted finisher scored. Positive and negative earliest public anchors '
                     'protect original legal returns rather than regressing all otherwise-good motions. Exclude complete physical release in each fold. '
                     'No nominal scoring, playback, shadow labels or observations after the early withdrawal inside the actor.',
               units='Normalized actual 5-joint command deltas; actuators and late TT487 control unchanged',
               gate='Same reached arrivals as acquisition, real direct-only native plays. Open the new 16 qualified releases only after >=2 '
                    'legally scored and powered repairs of distinct prior failed target receipts and no lost assigned prior paid controls.')
    if SUP.exists() and _read(SUP)['design']!=basis:raise ValueError('Changed learner after prospective direct replay')
    legal=[];bad=[];W=[]
    for z in s['rows']:
        i=z['group'];F=z['data'];base=F['cheap']['baseline_legal'];
        good=[(k,g) for k,g in F.items() if g['earned'] and g['actual_powered']]
        if good:
            role,row=max(good,key=lambda v:(v[1]['continuation']-v[1]['baseline_score'],v[0]=='cheap'))
            # Retain genuinely novel paid movement, and differences that keep
            # prior legal receipts while improving actual subsequent play.
            move=any(w['material'] for w in row['windows']);
            credit=move and (not base or row['continuation']>row['baseline_score']);
            if credit:
                legal.append(dict(group=i,key=row['origin'],score=1.,role=role,did_repair=not base));
                for w in row['windows']:
                    if w['body_key'] is not None:
                        W.append(dict(group=i,key=w['body_key'],action=w['delta']))
        original=F['cheap']['origin']
        lost=(base and any(not r['legal'] for r in F.values()));
        if lost or not good:
            bad.append(dict(group=i,key=original,score=-1. if lost else -.25,role='protection' if lost else 'no-earned-prefix'))
    D=dict(design=basis,anchors=[*legal,*bad],windows=W);
    if not SUP.exists():_write(SUP,D)
    return s,D


def crossplay(cores):
    s,B=stage();plan=t.seal();
    if not s['gate']:
        _write(SCORE,dict(summary='No adequate genuinely earned early authority. No pupil fit or held launch.',exam=False,teacher=_hash(t.RESULT)))
        return _read(SCORE)
    J=[]
    for z in plan['cases']:
        i=z['origin']['id'];r=z['origin'];n=z['cue']['n'];
        J.append((str(i),r['card'],r['shot'],'pupil',n,None,{**B,'exclude':[i]}))
    T=t.batch(LOO,J,cores,_hash(SUP));R={q['key']:q for q in T['rows']};orig={q['key']:q['result']['record'] for q in _read(t.src.CONTROL)['rows']};
    C=Counter();rows=[]
    for z in plan['cases']:
        i=str(z['origin']['id']);d=t.pair(orig[i],R[i],z);
        C.update(new_legal=d['earned'] and not d['baseline_legal'],new_powered=d['earned'] and d['actual_powered'] and not d['baseline_legal'],
                 lost=d['baseline_legal'] and not d['legal'],material=d['active_material']>0,prior=d['baseline_score'],direct=d['continuation']);
        rows.append(dict(id=int(i),leg=z['origin']['leg'],data=d))
    gate=bool(C['new_powered']>=2 and not C['lost']);D=t.src.normalize(dict(teacher=_hash(t.RESULT),public_samples=_hash(SUP),source=_hash(LOO),exam=gate,counts=C,rows=rows));
    _write(SCORE,D)
    if gate:_write(t.PUPIL,B)
    print('TT505 autonomous early plays',D['counts'],gate,flush=True);return D


def verified_matches(a,b):
    marks=next((j for j,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y),min(len(a['actions']),len(b['actions'])));
    c=t.STOCK.source.direct.lesson.prior.arrival;X,Y=[q['placements']['delivered'] for q in (a,b)];A,B=map(lambda d:rally_outcomes(d['events']),(a,b));
    out=[]
    for i,(x,y) in enumerate(zip(X,Y)):
        if (x['far_contact']['time']*60.>marks+1.e-9 or c(a['events'],x)!=c(b['events'],y)):
            break
        out.append(dict(legal=[A[i]['legal'],B[i]['legal']],powered=[A[i]['powered'],B[i]['powered']],receipt=i+1))
    return out


def exams(cores):
    s=_read(SCORE)
    if not s['exam']:return s
    p=t.seal();f=_read(t.PUPIL);J=[]
    for c in p['held']:
        for r in ('stock','pupil'):
            J.append((f"{c['id']}/{r}",c,p['shots'][str(c['id'])],r,None,None,f if r=='pupil' else None))
    T=t.batch(HELD,J,cores,_hash(t.PUPIL));B={q['key']:q for q in T['rows']};P=[];C={}
    for c in p['held']:
        x,y=[B[f"{c['id']}/{r}"] for r in ('stock','pupil')];J=verified_matches(x['record'],y['record']);
        P.append(dict(id=c['id'],scope=c['exposure'],grades=[x['summary'],y['summary']],same=J,
                      material_pupil_receipts=len({a['n'] for a in y['record']['leases'] if a['material']})))
    for j,r in enumerate(('stock','pupil')):
        F=[q['grades'][j] for q in P];u=[q['legal'] for q in F];
        C[r]=dict(median=float(np.median(u)),median_playable=float(np.median([q['legal'] for q in F if not q['no_feed']])),
                  zero_playable=sum(not q['no_feed'] and not q['legal'] for q in F),legal=sum(u),
                  powered=sum(q['powered'] for q in F),no_feed=sum(q['no_feed'] for q in F),complete_n=sum(q['completed'] for q in F))
    R=[q for p0 in P for q in p0['same']];
    end=dict(E= C, paired=P,matching=len(R), gained=sum(q['legal']==[False,True] for q in R),lost=sum(q['legal']==[True,False] for q in R),held=_hash(HELD));
    _write(END,end);print('TT505 independent complete points',C,flush=True);return end


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--cores',type=int,nargs='+',default=[2,4]);a=p.parse_args();crossplay(a.cores);exams(a.cores)
