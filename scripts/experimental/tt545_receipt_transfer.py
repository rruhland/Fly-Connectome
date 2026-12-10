"""Teacher-free TT545 natural receipt check after the attained-body gate."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt545_blade_skill as s
from .tt4_transfer_trial import _read,_write,_hash
from .tt_rally_credit import rally_outcomes

ROOT=s.ROOT
PLAN=ROOT/'native-protocol.json'
RESULT=ROOT/'native-results.json'
NAMES=('stock','basic','decoupled')
CAP=250


def seal():
    p=s.check()
    body=_read(s.OUT)
    if not body['go_to_play']:raise ValueError('Held independent body qualification did not pass')
    q=dict(core_body=_hash(s.PLAN),body_result=_hash(s.OUT),fit=_hash(s.PLANT),source=_hash(Path(__file__)),
           scope='Four natural missed and four earlier natural paid receipts, from source parents absent from '
                 'body acquisition. No earlier disturbance or archived trajectory input. Held source cameras and controls '
                 'reissue unchanged until only the present law takes effect. Compare real legal and following legal awards.')
    if PLAN.exists():
        if _read(PLAN)!=q:raise ValueError('Frozen natural assessment changed')
    else:_write(PLAN,q)
    return p


def inferred_instruction(fit,r,base):
    _,res=s.M.WORLD[0];_,_,stride,lo,hi=res
    nominal=np.clip(r.ref+np.asarray(base)*stride,lo,hi)
    cmd,last,actual,previous=s.mapper().predict([nominal,r.ref,r.q,r.prev])
    now=s.measure(actual,previous)
    wanted=s.measure(cmd,last)
    # The desired pair is a local physical interpretation of the player's
    # current reference change, not an external trajectory or an old hit.
    desired=now[:2]+np.clip(wanted[:2]-now[:2],-s.SCALE[:2],s.SCALE[:2])
    a=np.asarray(fit);dq=np.r_[s.features(r.q,r.prev,r.ref),np.asarray(base)[:5]]@a
    target=r.q.copy();target[:5]+=dq
    translation=s.mapper().predict(target)[0][[0,2]]
    return np.r_[desired,translation]


def working(r):
    return r.x is not None and r.x[4]<-1.10 and -1.58<r.x[1]<-1.12


def branch(c,p,r,role,w):
    a,_=s.M.WORLD[0];j=c['leg'];changed=[]
    def policy(row,base):
        return s.control(w,row,base,inferred_instruction(w,row,base),role)
    for k in range(CAP):
        use=working(r) and role!='stock'
        row=s.tick(r,policy if use else None)
        if use:changed.append(max(abs(np.asarray(row['u'])-row['base'])))
        own=rally_outcomes(a.events)
        if r.done or r.capped or len(own)>j+1 and own[j+1]['reward'] is not None:break
    ev=list(a.events); pl=a.point_placements();R=rally_outcomes(ev)
    z=pl['delivered'][j] if len(pl['delivered'])>j else None
    want=s.f.S.V.T.origin.arrival(p['events'],p['placements']['delivered'][j])
    got=s.f.S.V.T.origin.arrival(ev,z) if z and z['near_bounce'] else None
    if want!=got:raise ValueError('The physically delivered study ball differs')
    if role=='stock' and p['actions'][:len(r.rows)]!=[x['u'] for x in r.rows]:
        raise ValueError('Exact natural stock control parity failed')
    return dict(role=role,incoming=got,events=ev,placements=pl,rows=r.rows,
                current=R[j] if len(R)>j else None,next=R[j+1] if len(R)>j+1 else None,
                changes=changed,censored=bool(not(r.done or len(R)>j+1 and R[j+1]['reward'] is not None)))


def native(core):
    p=seal();w=_read(s.PLANT)['weights'];s.C.worker([core])
    for c in p['roots']:
        if c['role']=='train':continue
        file=ROOT/f"natural-{c['index']:02d}.json.gz"
        if file.exists():continue
        p0=s.source(c)
        with patch.object(s.M.C.core,'draw',s.C.plan.DRAW),s.C.NEAR.local.partner.enabled([]):
            b=s.settle_start(c,p0)
            if b is None:k=dict(case=c,status='no_public_start')
            else:
                start=b.snapshot()
                d={role:branch(c,p0,s.f.load(start),role,w) for role in NAMES}
                k=dict(case=c,status='resolved',branches=d)
        _write(file,s.C.servo.util.normalize(k))
        print('TT545 natural',c['id'],k['status'],
              [k['branches'][r]['current'] for r in NAMES] if k['status']=='resolved' else '',flush=True)
    summarize()


def summarize():
    p=seal()
    z=[_read(ROOT/f"natural-{c['index']:02d}.json.gz") for c in p['roots'] if c['role']!='train']
    rows=[]
    for v in z:
        if v['status']!='resolved':rows.append(v);continue
        a={}
        for k in NAMES:
            d=v['branches'][k]
            a[k]=dict(current=None if not d['current'] else d['current']['reward'],
                      next=None if not d['next'] else d['next']['reward'],censored=d['censored'],
                      peak=max(d['changes'],default=0.))
        rows.append(dict(case=v['case'],status=v['status'],roles=a))
    okay=[x['roles'] for x in rows if x['status']=='resolved']
    out=dict(rows=rows,
         metrics={k:dict(current=sum(q[k]['current']==1 for q in okay),next=sum(q[k]['next']==1 for q in okay),
              repairs=sum(q['stock']['current']==0 and q[k]['current']==1 for q in okay),
              lost_paid=sum(q['stock']['current']==1 and q[k]['current']==0 for q in okay)) for k in NAMES})
    _write(RESULT,out);print('TT545 natural results',out['metrics'],flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('native','report'))
    a.add_argument('--core',type=int,default=2);v=a.parse_args()
    if v.stage=='native':native(v.core)
    else:summarize()
