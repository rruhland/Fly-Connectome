"""Native matched-command audit for the fixed TT1001 direct response."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tt1001_exit_reflex as T, tt668_native_crossover as N
from .tt4_transfer_trial import _read, _write, _hash

B,Y,S = T.B,T.B.Y,T.B.S
ROOT = Path('artifacts/tt1002_native_exit')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(T.PLAN)
    s = _read(T.ROOT/'summary.json')
    rows,info = B.read(T.PLAN,T.path)
    assert not s['stats']['advance'] and s['files']==info['files']
    files = [Path(__file__),T.PLAN,T.ROOT/'summary.json',Path(N.__file__),Path(N.O.__file__)]
    files.extend(T.path(i) for i in range(len(info['files'])))
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    todo = [[r['game'],r['j'],r['k']] for r in rows if r['note'][0]['change']]
    assert len(todo)==33
    _write(PLAN,dict(games=p['games'],pins=p['pins'],todo=todo,
        method='TT1001 missed its threshold for live games. Audit the unchanged fit '
        'on all 33 interventions by native matched reissue. Rebuild every +10 input '
        'and direct edit from the original public command prefix. Reissue original '
        'and learned with actual feedback for ten controls, then hold. Verify the '
        'incoming trajectory, award, events digest and command replay. This removes '
        'the isolated scorer tail, which applies zero drive with feedback after the '
        'ten active controls. Report timing and misses descriptively. No new streaks '
        'or adjustments. Do not advance from this diagnostic.'))


def direct(m,mem,w,pt,models):
    m.pre = w['pre']
    move = Y.Select(m,mem)
    prev = np.array(w['pre'][-1]['q'])
    for j,r in enumerate(w['ticks'][:11]):
        x,q,ref = r['x'],np.array(r['q']),np.array(r['ref'])
        u = move.step(j,x,q,prev,ref,m.limits)
        assert u.tolist()==pt['actions'][w['t']+j]
        if j<10:
            prev = q
    p = B.gesture(m,move,x,q,prev,ref)
    coef,note = T.target(p,models)
    original = np.array(p['drive'])
    return p,original,original+np.einsum('i,ijk->jk',coef,p['basis']),note


def audit(a,m,mem,pt,k,r,models):
    w = pt['windows'][k]
    p,base,edit,note = direct(m,mem,w,pt,models)
    assert p == r['packet'] and note == r['note'][0] and note['change']
    expected = base+np.einsum('i,ijk->jk',r['coeff'][1],p['basis'])
    np.testing.assert_array_equal(expected, edit)
    assert a.joints.tolist()==p['q']
    d = pt['placements']['delivered'][k]
    case = dict(leg=k,arrival=N.A.receipts.arrival(pt['events'],d))
    state = N.O.save(a)
    h = w['ticks'][9:11]
    result = [N.execute(case,state,h,x,m.actor,True) for x in (base,edit)]
    N.O.load(a,state)
    assert r['paid']==result[0]['legal']
    return dict(case=case,game=r['game'],j=r['j'],k=k,opening=r['opening'],
                isolated=r['legal'][:2],result=result)


def path(i):
    return ROOT/f'game-{i:02}.json.gz'


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([0])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = Y.motor('early')
    with np.load(T.MODEL) as data:
        models = data['bias'],data['response']
    with Y.course(a), S.C.NEAR.local.partner.enabled([]):
        for i,src in enumerate(p['games']):
            if path(i).exists():
                continue
            start = process_time()
            todo = [(j,k) for l,j,k in p['todo'] if l==i]
            g = _read(Path(src))
            mem = Y.G.Memory('carry',g['start'])
            matrix = {(r['j'],r['k']):dict(r,game=i) for r in _read(T.path(i))['rows']}
            rows = []
            for j,pt in enumerate(g['points']):
                if any(l==j for l,k in todo):
                    a.launch(pt['shot'],card=pt['card'])
                    a.partner.reset(seed=pt['card']['seed'])
                    t = 0
                for k,c in enumerate(pt['credit']):
                    if (j,k) in todo:
                        while t < pt['windows'][k]['t']+10:
                            end,cap,_ = N.O.advance(a,pt['actions'][t])
                            assert not end and not cap
                            t += 1
                        rows.append(audit(a,m,mem,pt,k,matrix[j,k],models))
                    mem.update(c['eligibility'],c['legal'])
            assert mem.state()==g['end']
            _write(path(i),dict(protocol=_hash(PLAN),cpu=process_time()-start,rows=rows))
            print(i,len(rows),round(process_time()-start,1),flush=True)
    report()


def report():
    records = [_read(path(i)) for i in range(len(_read(PLAN)['games']))]
    assert all(z['protocol']==_hash(PLAN) for z in records)
    rows = sum([z['rows'] for z in records],[])
    assert [[r[k] for k in ('game','j','k')] for r in rows]==_read(PLAN)['todo']
    files = [_hash(path(i)) for i in range(len(records))]
    agree = sum([u['legal'] for u in r['result']]==r['isolated'] for r in rows)
    y = np.array([[u['legal'] for u in r['result']] for r in rows],bool)
    s = dict(n=len(rows),agree=agree,saved=int((~y[:,0]&y[:,1]).sum()),
             lost=int((y[:,0]&~y[:,1]).sum()),wins=y.sum(0).tolist(),
             first=int(sum(r['opening'] and a and not b for r,(a,b) in zip(rows,y,strict=True))))
    print(s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,stats=s,
                                    cpu=sum(z['cpu'] for z in records)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
