"""Test older full skill with the literal final carried learner and exploration off."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from . import tt571_consolidation as C, tt571_online as O, tt571_public_online as P
from .tt4_transfer_trial import _read, _write, _hash
from .tt_rally_credit import rally_outcomes

ROOT=P.ROOT;PLAN=ROOT/'after-online-protocol.json';RESULT=ROOT/'after-online-results.json'


def seal():
    p=C.A.check()
    with P.public_execution():q=O.check()
    d=dict(schema='tt571-complete-old-physical-play-after-carried-public-only-learning',
        online=_hash(P.PLAN),fit=_hash(C.MODEL),ordinary_roster=[r['id']for r in p['retention']],
        pins={str(f):_hash(f)for f in (Path(__file__),P.PLAN,C.MODEL,C.A.PLAN,C.EXAM)},
        approach='All 12 original previous TT553 retained complete-game assignments in the same original '
                 'physical court and reply schedules. Run the actual final carried weights from public online '
                 'stream index 23, with no exploration or learning. Compare to both exact original TT553 and '
                 'the saved physical equal-start balanced initializer without exploration. No old result '
                 'chooses the adaptive checkpoint, threshold or disposition of a control.')
    if PLAN.exists() and _read(PLAN)!=d:raise ValueError('Insufficiently reproducible post-course plan')
    if not PLAN.exists():_write(PLAN,d)
    return d


class NoProbe(C.Policy):
    def __init__(self,model,state):
        super().__init__(model);self.history=state

    def select(self,f):
        _,b=super().select(f)
        z={k:v+self.history.adjustment(k,f)for k,v in b.items()if v>-.9999}
        a=max(z,key=z.get) if z and max(z.values())>C.ADV else 'zero'
        return a,z


def file(i):return ROOT/f'after-online-{i:02}.json.gz'


def play(core,part,parts):
    t=seal();p=C.A.check();latest=P.file('carried',23);last=_read(latest)
    if not last['complete'] or last['protocol']!=_hash(P.PLAN):raise ValueError('Use the literal complete carried endpoint')
    m=_read(C.MODEL)['groups']['balanced'];state=O.Experience(m,last['current'])
    C.A.S.C.worker([core]);finger=_hash(PLAN);saved=_hash(latest)
    for i in range(len(p['retention'])):
        if (i//2)%parts!=part:continue
        d,k,release=C.context(p,'retention',i);f=file(i)
        z=_read(f) if f.exists() else dict(role='carried-no-update',protocol=finger,endpoint=saved,index=i,
                                            points=[],returns=0,complete=False)
        if z['protocol']!=finger or z['endpoint']!=saved:raise ValueError('Changed actual carried endpoint')
        if not z.get('censored'):C.A.S.match.verify_stream(z,d,k)
        while not (z['complete'] or z.get('censored')):
            n=len(z['points']);c,shot=C.A.S.match.serve(d,k,n)
            one=C.episode(c,shot,n,z['returns'],NoProbe(m,state));z['points'].append(one)
            if one['reason']=='timeout':z['censored']=True;_write(f,z);break
            z.update(returns=one['closing_count'],complete=one['reason']=='arm_fault')
            C.A.S.match.verify_stream(z,d,k);_write(f,z)
        print('TT571 older post-course',i,release,z['returns'],z['complete'],flush=True)


def report():
    t=seal();p=C.A.check();rows=[]
    for i in range(len(p['retention'])):
        d,k,release=C.context(p,'retention',i);data={r:_read(C.dest('retention',i,r))for r in ('tt553','balanced')}
        data['carried-end']=_read(file(i));results={}
        for r,z in data.items():
            if z['complete']:C.A.S.match.verify_stream(z,d,k)
            elif not z.get('censored'):raise ValueError('Unfinished physically played older retention')
            actual=[a for q in z['points']for a in rally_outcomes(q['events'])]
            results[r]=dict(score=z['returns']if z['complete']else None,opening=actual[0]['legal']if actual else None,
                            powered=sum(a['powered']for a in actual),unbroken=max(len(q['counted_times'])for q in z['points']),
                            changed=sum(q['changed']for q in z['points']))
        rows.append(dict(id=release,old_width=d['assessment'][k]['exposure'],score=results))
    scores={}
    for r in ('tt553','balanced','carried-end'):
        a=[z['score'][r]for z in rows];v=[d['score']for d in a if d['score']is not None]
        scores[r]=dict(n=len(v),scores=v,total=sum(v),median=median(v)if v else None,zeros=v.count(0),
                       opening_losses=sum(z['opening']is False for z in a),powered=sum(z['powered']for z in a))
    _write(RESULT,dict(protocol=_hash(PLAN),endpoint=_hash(P.file('carried',23)),score=scores,rows=rows))
    print('TT571 post-course old skills',scores,flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('task',choices=('seal','play','report'))
    a.add_argument('--core',type=int,default=3);a.add_argument('--part',type=int,default=0);a.add_argument('--parts',type=int,default=3);q=a.parse_args()
    if q.task=='play':play(q.core,q.part,q.parts)
    else:globals()[q.task]()
