"""Only qualifying repeated-reply teaching opens independently assigned whole play."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from . import tt582_downstream_practice as P, tt582_downstream_fit as F
from .tt4_transfer_trial import _read, _write, _hash
from .tt_rally_credit import rally_outcomes

A=P.A;C=P.C;ROOT=P.ROOT
PLAN=ROOT/'whole-protocol.json'
RESULT=ROOT/'whole-results.json'
ROLES=('stock','one','many')


def seal():
    p=P.check();z=_read(F.REPORT)
    if not z['held_clear']or z['fit']!=_hash(F.MODEL):
        raise ValueError('No earned physical held advantage for repeated-future training')
    q=dict(schema='tt582-whole-physical-after-independent-repeated-reply-gate',
        pins={str(f):_hash(f)for f in (Path(__file__),Path(F.__file__),P.PLAN,F.MODEL,F.REPORT)},
        same_initial_domains=True,retention_n=len(p['old']),fresh_n=len(p['fresh']['assessment']),
        method='All original fresh starts and routes and both physical direct learned variants. '
               'Both widths, existing opponent, actual causal choices every live selected ball. '
               'Natural win carry and old paid whole streams. Do not choose an endpoint afterwards.')
    if PLAN.exists():
        if _read(PLAN)!=q:raise ValueError('Changed frozen whole assessment')
    else:_write(PLAN,q)
    return q


def context(p,stage,i):
    if stage=='fresh':
        return p['fresh'],i,p['fresh']['assessment'][i]['id']
    return C.context(A.check(),'retention',p['old'][i]['index'])


def file(stage,role,i):
    return ROOT/f'{stage}-{role}-{i:02}.json.gz'


def play(core,part,parts):
    seal();m=_read(F.MODEL);p=P.check()
    A.S.C.worker([core])
    for name,n in (('fresh',len(p['fresh']['assessment'])),('old',len(p['old']))):
        for i in range(n):
            if i%parts!=part:continue
            d,k,r=context(p,name,i)
            roles=ROLES if name=='fresh'else ROLES[1:]
            for role in roles:
                dst=file(name,role,i);tag=_hash(PLAN)
                z=_read(dst)if dst.exists()else dict(protocol=tag,role=role,points=[],returns=0,complete=False)
                if z['protocol']!=tag:raise ValueError('Earlier recorded actor changed')
                if not z.get('censored'):A.S.match.verify_stream(z,d,k)
                v=None if role=='stock'else F.Value(m['models'][role],m['physical_common'])
                while not z['complete']and not z.get('censored'):
                    j=len(z['points']);c,shot=A.S.match.serve(d,k,j)
                    once=C.episode(c,shot,j,z['returns'],F.Player(role,v));z['points'].append(once)
                    if once['reason']=='timeout':
                        z['censored']=True
                    else:
                        z.update(returns=once['closing_count'],complete=once['reason']=='arm_fault')
                        A.S.match.verify_stream(z,d,k)
                    _write(dst,z)
                print('TT582 whole',name,role,i,r,z['returns'],flush=True)


def result():
    seal();p=P.check();a={}
    for stage,n in (('fresh',len(p['fresh']['assessment'])),('old',len(p['old']))):
        q=[]
        for i in range(n):
            d,k,r=context(p,stage,i);out={}
            for role in ROLES:
                f=Path(p['old'][i]['baseline'])if stage=='old'and role=='stock'else file(stage,role,i)
                z=_read(f)
                if z['complete']:A.S.match.verify_stream(z,d,k)
                elif not z.get('censored'):raise ValueError('Unfinished full assessment')
                s=[a for pt in z['points']for a in rally_outcomes(pt['events'])]
                out[role]=dict(score=z['returns']if z['complete']else None,answered=sum(a['powered']for a in s),
                    opening=s[0]['legal']if s else None,
                    best=max(len(pt['counted_times'])for pt in z['points']),sha256=_hash(f))
            q.append(dict(id=r,width=d['assessment'][k]['exposure'],roles=out))
        count={}
        for role in ROLES:
            s=[r['roles'][role]for r in q];y=[v['score']for v in s if v['score']is not None]
            count[role]=dict(scores=[v['score']for v in s],total=sum(y),median=median(y)if len(y)==n else None,
                answered=sum(v['answered']for v in s),opening_faults=sum(v['opening']is False for v in s),
                best_unbroken=max(v['best']for v in s))
        a[stage]=dict(rows=q,summary=count)
    _write(RESULT,dict(protocol=_hash(PLAN),native=a))
    print('TT582 complete physical', {k:v['summary']for k,v in a.items()},flush=True)


if __name__=='__main__':
    b=ArgumentParser(description=__doc__)
    b.add_argument('stage',choices=('seal','play','result'))
    b.add_argument('--core',type=int,default=3)
    b.add_argument('--part',type=int,default=0)
    b.add_argument('--parts',type=int,default=2)
    q=b.parse_args()
    if q.stage=='play':play(q.core,q.part,q.parts)
    else:globals()[q.stage]()
