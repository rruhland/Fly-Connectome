"""Verify TT888 restoration in live optics and compare the older memory on the same packets."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt1610_restore_readout as L
from .tt4_transfer_trial import _hash, _read, _write

ROOT,W,R,T,M = L.ROOT,L.W,L.R,L.T,L.M
OUTPUT = ROOT/'summary.json'


def trial(a,models,state,entry,r):
    g = _read(Path(r['f']))
    p = M.opening(g)
    w = p['windows'][0]
    j = w['t']
    case = dict(leg=0,paid=p['credit'][0]['legal'],arrival=R.O.A.receipts.arrival(
        p['events'],p['placements']['delivered'][0]))
    with W.context(a,r['panel']),R.S.C.NEAR.local.partner.enabled([]):
        saved = R.setup(a,p,w,0)
        assert saved[-1]==w['pre']
        baseline = R.O.branch(case,saved[0],np.array(p['actions'][j:j+170]))
        # The archived player resumes preparation after window expiry.
        # The isolated branch instead holds until the award. Match actions
        # only while active and compare events against the same held finish.
        archived = p['actions'][j:j+len(w['ticks'])]
        held = R.O.branch(case,saved[0],np.array(archived))
        assert held['legal']==baseline['legal']==case['paid']
        branches = []
        for i,m in enumerate(models):
            z = M.N.trial(a,m,saved,p,case,T.Memory('carry',state),np.zeros(6),1)
            u,v = z['tape'],z['packets']
            assert z['replay']['commands']==R.digest_json(u)
            assert v[:11]==w['ticks'][:11]
            delta = next((k for k,(x,y) in enumerate(zip(u,archived)) if x!=y),None)
            info = entry['variants'][i]
            assert delta==info['first'], (r['launch'],i,delta,info['first'])
            if delta is None:
                assert z['replay']['events']==held['events']
            # Test both memories on the entire changed observation stream.
            live = dict(w,ticks=v)
            for mem in (T.Memory('carry',state),W.Q.memory(g)):
                actions,note = M.inspect(m,mem,live)
                assert actions==u[:len(v)] and not np.any(u[len(v):])
                assert (note or {}).get('adjust')==info['adjust']
            if i==0:
                assert z['replay']['legal']==r['prior']
                if r['witness']:
                    assert z['replay']==r['witness']['prior']
            if i==1 and r['panel']==892:
                assert info['adjust']==entry['original'] and delta is None
            body = M.detail(a.events) if z['replay']['hit'] else None
            branches.append(dict(replay=z['replay'],same_memory=True,first=delta,body=body))
    return dict(launch=r['launch'],arrival=case['arrival'],baseline=baseline,held=held,branches=branches)


def stats(rows):
    y = np.array([r['legal'] for r in rows])
    return dict(n=len(rows),legal=y.sum(0).tolist(),changed=sum(bool(r['native']) for r in rows),
                saved=[r['launch'] for r in rows if r['legal']==[False,True]],
                lost=[r['launch'] for r in rows if r['legal']==[True,False]],
                displaced_archived=[r['launch'] for r in rows if r['archived'] and not r['legal'][1]])


def run(slot):
    start = process_time()
    p,s = _read(L.PLAN),_read(L.SCREEN)
    assert s['protocol']==_hash(L.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    R.S.C.worker([int(slot)])
    a = R.S.M.WORLD[0][0]
    a.max_steps = 1000000
    models = L.players(p['rule'])
    state = _read(M.BASE)['end']
    rows = []
    for entry,r in zip(s['rows'],_read(W.OUT)['rows'],strict=True):
        assert (r['panel'],r['slot'],r['launch'])==(entry['panel'],entry['slot'],entry['launch'])
        native = None
        y = [r['archived']]*2
        if any(v['first'] is not None or v['adjust'] for v in entry['variants']):
            f = ROOT/f"native-{r['launch']}.json"
            if not f.exists():
                t = process_time()
                result = trial(a,models,state,entry,r)
                _write(f,dict(screen=_hash(L.SCREEN),runner=_hash(Path(__file__)),
                              cpu=process_time()-t,**result))
            z = _read(f)
            assert z['screen']==_hash(L.SCREEN) and z['runner']==_hash(Path(__file__))
            assert z['launch']==r['launch']
            native = _hash(f)
            y = [b['replay']['legal'] for b in z['branches']]
            print(r['panel'],r['launch'],y,round(process_time()-start,1),flush=True)
        assert y[0]==r['prior']
        rows.append(dict(group=r['group'],panel=r['panel'],slot=r['slot'],launch=r['launch'],
                         archived=r['archived'],legal=y,native=native))
    groups = {name:stats([r for r in rows if r['group']==name]) for name in
              ['rapid','standard','practice','reference']}
    ok = ({8867,12156}.issubset(groups['standard']['saved']) and
          not any(v['lost'] for v in groups.values()) and not groups['rapid']['displaced_archived'])
    _write(OUTPUT,dict(screen=_hash(L.SCREEN),runner=_hash(Path(__file__)),rows=rows,
                       passed=ok,groups=groups,cpu=process_time()-start))
    print(groups,ok)


if __name__=='__main__':
    run(sys.argv[1])
