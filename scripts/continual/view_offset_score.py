"""CL099. Can one correction recalibrate the apparent size of the other grip?"""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from .view_offset import ROOT,PLAN,prior,_write,_read,digest

SCHEDULES = dict(intact=(0,0,0,0),forward=(1,1,1,1),back=(2,2,2,2),
                 return_forward=(0,1,1,0),return_back=(0,2,2,0))
ROLES = ('align','frozen','append','cold','reset','reverse','wins','faults')


def play(role,keys,bank,traces):
    history = []
    memory = [] if role=='cold' else list(bank)
    centers = {v:float(np.median([z for z,y in bank if y==v])) for v in (-.12,.12)}
    offset = 0.
    for (a,i),key in zip(prior.ORDER,keys,strict=True):
        correction = None if key is None or role=='reset' else prior.lookup(memory,key-offset)
        policy = prior.BY_VALUE[correction] if correction is not None else 'reset'
        g = traces[a,i,policy]
        event = None
        before = offset
        if key is not None and role not in ('reset','frozen'):
            event = prior.evidence(g,role)
            if event:
                value = event['value']
                if role in ('append','cold'):
                    memory.append((key,value))
                else:
                    offset = key-centers[-value if role=='reverse' else value]
        history.append(dict(slot=a,round=i,key=key,policy=policy,score=g['returns'],
                            opening=bool(g['returns']),before=before,after=offset,write=event))
    return history


def panel(history):
    scores = [r['score'] for r in history]
    return dict(scores=scores,total=sum(scores),median=float(np.median(scores)),zeros=scores.count(0),
                rounds=np.reshape(scores,(4,4)).sum(1).tolist(),
                writes=sum(r['write'] is not None for r in history),
                resets=sum(r['policy']=='reset' for r in history))


def contrast(history,ref):
    diffs = [p['score']-q['score'] for p,q in zip(history,ref,strict=True)]
    gain = [i for i,(p,q) in enumerate(zip(history,ref)) if p['opening'] and not q['opening']]
    loss = [i for i,(p,q) in enumerate(zip(history,ref)) if q['opening'] and not p['opening']]
    net = sum(diffs)
    return dict(gain=gain,loss=loss,total=net,without_best=net-max(diffs),
                passed=len(gain)-len(loss)>=2 and net>=2 and net-max(diffs)>0)


def report():
    sys.setrecursionlimit(5000)
    start = process_time()
    files = {PLAN,Path(__file__),Path(prior.__file__),prior.ROOT/'results.json'}
    ref = _read(prior.ROOT/'results.json')
    assert all(digest(p)==h for p,h in ref['pins'].items())
    bank = prior.earlier()
    assert [list(p) for p in bank]==ref['prior']
    traces,frames,commands,_ = prior.catalog(files)
    cpu = 0.
    keys = {}
    for a in range(4):
        src = ROOT/f'views-{a}.json'
        files.add(src)
        d = _read(src)
        assert all(digest(k)==h for k,h in d['pins'].items())
        cpu += d['cpu']
        with np.load(src.with_suffix('.npz')) as f:
            for i,photos in enumerate(f['rgb']):
                np.testing.assert_array_equal(photos[0],frames[a,i])
                keys[a,i] = [prior.key(frame) for frame in photos]
    cases = {}
    for name,trajectory in SCHEDULES.items():
        stream = [keys[a,i][trajectory[i]] for a,i in prior.ORDER]
        hist = {k:play(k,stream,bank,traces) for k in ROLES}
        stats = {k:panel(rows) for k,rows in hist.items()}
        contrasts = {k:contrast(hist['align'],hist[k]) for k in ROLES[1:]}
        cases[name] = dict(history=hist,stats=stats,contrasts=contrasts,
                           passed=all(contrasts[k]['passed'] for k in ('frozen','append')))
    for name,earlier in [('append','warm'),('cold','cold'),('reset','reset')]:
        assert [z['policy'] for z in cases['intact']['history'][name]]==[z['policy'] for z in ref['history'][earlier]]
    return dict(cases=cases,passed=all(cases[k]['passed'] for k in ('forward','back')),
                cpu=process_time()-start,render_cpu=cpu,commands=commands,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['passed'],out['render_cpu'],out['cpu'])
    for k,v in out['cases'].items():
        print(k,[(r,a['total'],a['zeros']) for r,a in v['stats'].items()])
