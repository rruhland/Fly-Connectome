"""Play the transferred corrective motor against a live partner up to thirty."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt887_credit_transfer as B, tt888_direct_credit as Q
from .tt4_transfer_trial import _read,_write,_hash

E,K,V = Q.E,Q.K,Q.K.K.V
S,R = E.S,K.D.R
ROOT = Path('artifacts/tt889_transfer_games')
PLAN = ROOT/'protocol.json'
INDICES = [0,1,2,3,4,5,12,13,14,15,16,17]


def old(i):
    return R.ROOT/f'game-{i:02}.json.gz'


def path(i):
    return ROOT/f'play-{i:02}.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    a = _read(B.ROOT/'summary.json')
    assert a['stats']['locked']['advance']
    assert _read(Q.ROOT/'summary.json')['counts'][1:]==[4,5,41]
    history = _read(R.ROOT/'summary.json')
    files = [Path(m.__file__) for m in (B,Q,E,K,V,V.T,R,R.X,E.J.C,E.J.G,S.match,E.M)]
    files += [Path(__file__),Q.PLAN,B.PLAN,Q.PRIOR,B.ROOT/'summary.json',Q.ROOT/'summary.json',
              R.PLAN,R.ROOT/'summary.json',R.X.PLAN,E.PLAN,E.path('carry',23)]
    for i in range(24):
        assert _hash(old(i))==history['files'][i]
        files.append(old(i))
    initial = _read(E.path('carry',23))['end']
    assert initial['n']==[172,5638] and len(initial['lessons'])==187
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        indices=INDICES,rule=_read(Q.PRIOR)['rule'],start=initial,
        method='Live historical TT614 and TT708 first six each. Continue '
        'from TT872 in independent blocks of three starts with online '
        'timing and competence. Fixed TT886 adjustment. Play from launch '
        'to arm fault or thirty, preserving awards through opponent misses. '
        'Compare capped results to earlier TT861 with own original memory, '
        'command verification for every recorded active stroke. All TT861 '
        'scores and trigger positions known. Costs and reply rate through '
        'cap. Record unanswered at cap separately. Historical pilot only.',
        gate='For extension to next six per deck need >=7 reached vs six, '
        '>= prior capped total, no more zeros, no lost opening and >=99% '
        'answers excluding final capped awards. For all 24 need >=14 '
        'reached vs twelve, greater capped total and same protections. '
        'Do not promote on training diagnostics alone.'))


def run(slot,second):
    p = _read(PLAN)
    if second:
        assert _read(ROOT/'pilot.json')['advance']
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    S.C.worker([slot])
    S.M.WORLD[0][0].max_steps = 1000000
    decks = _read(R.X.PLAN)['decks']
    m = Q.Motor(p['rule'])
    state = p['start']
    with E.context('carry'):
        for first in p['indices'][slot*3:slot*3+3]:
            i = first+6*second
            n,j = divmod(i,12)
            f = path(i)
            t = process_time()
            mem = E.memory('carry',state)
            if f.exists():
                z = _read(f)
                assert z['protocol']==_hash(PLAN) and z['start']==state
            else:
                pts,count = [],0
                while True:
                    card,shot = S.match.serve(decks[n],j,len(pts))
                    with S.C.NEAR.local.partner.enabled([]):
                        pt = V.play(m,mem,card,shot,count,None,None)
                    pts.append(pt)
                    count = pt['closing_count']
                    if pt['reason'] in ('reached','arm_fault'):
                        break
                z = dict(protocol=_hash(PLAN),index=i,points=pts,start=state,end=mem.state(),returns=count)
            clone,trace = E.verify(z,m,E.memory('carry',state),True)
            state = clone.state()
            assert z['end']==state
            if f.exists():
                assert z['trace']==trace
            else:
                E.write(f,dict(z,trace=trace,cpu=process_time()-t))
            print(i,z['returns'],flush=True)


def report(second):
    p = _read(PLAN)
    prev = _read(R.ROOT/'summary.json')['scores']
    rows = []
    for j in range(1+second):
        for k,b in enumerate(INDICES):
            i = b+6*j
            f = path(i)
            z = _read(f)
            if k%3==0:
                state = p['start']
            assert z['start']==state and z['protocol']==_hash(PLAN)
            count = replies = actions = 0
            for pt in z['points']:
                assert pt['opening_count']==count and pt['start']==state
                tally = S.match.PointCounter(count)
                tally.observe(pt['events'])
                count,state = tally.count,pt['end']
                assert count==pt['closing_count']
                assert pt['reason']==('reached' if count==30 else tally.finish()['reason'])
                replies += sum(o['powered'] for o in E.M.P.rally_outcomes(pt['events']))
                actions += sum(bool((c['eligibility'] or {}).get('adjust')) for c in pt['credit'])
            assert count==z['returns'] and state==z['end'] and pt['reason'] in ('reached','arm_fault')
            rows.append(dict(i=i,file=_hash(f),prior=min(30,prev[i]),new=count,replies=replies,
                             cpu=z['cpu'],adjusted=actions))
    hit = sum(r['new']==30 for r in rows)
    total = sum(r['new'] for r in rows)
    old_total = sum(r['prior'] for r in rows)
    replies = sum(r['replies'] for r in rows)
    lost = sum(r['new']==0 and r['prior']>0 for r in rows)
    ok = hit>=7*(1+second) and total>=old_total+second and not lost and replies>=.99*(total-hit)
    print(hit,total,old_total,replies,total-hit,lost,ok)
    _write(ROOT/('summary.json' if second else 'pilot.json'),dict(protocol=_hash(PLAN),rows=rows,
        reached=hit,total=total,prior=old_total,replies=replies,due=total-hit,lost=lost,advance=ok,
        cpu=sum(r['cpu'] for r in rows)))


if __name__=='__main__':
    cmd = sys.argv[1]
    extra = int(sys.argv[2]) if len(sys.argv)>2 else 0
    if cmd=='design':
        design()
    elif cmd=='report':
        report(extra)
    else:
        run(int(cmd),extra)
