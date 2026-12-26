"""CL1375. Offline stress test of velocity-dependent normal response."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import surface_motor as practice, release_runway as start
from .release_runway import fork,run

ROOT = Path('artifacts/cl1375_speed_loss')
DELTA = dict(lower=-.08,same=0.,higher=.14)


def response(speed,delta):
    x = min(1.,max(0.,(1.85-speed)/.35))
    return delta*x*x*(3-2*x)


def source(delta):
    if not np.isfinite(delta) or abs(delta)>.2:
        raise ValueError('Invalid adjustment')
    raw = fork.source()
    key = 'if(approach<0){'
    assert raw.count('(1+s.elastic)')==2 and raw.count(key)==1
    return raw.replace('(1+s.elastic)','(1+s.elastic+adjustment)').replace(key,key+f'''
        const double p_speed=std::clamp((1.85+approach)/.35,0.,1.);
        const double adjustment=({float(delta)})*p_speed*p_speed*(3-2*p_speed);''')


def plants(stack,values=DELTA):
    result = {}
    for k,d in values.items():
        code = source(d)
        with patch.object(fork,'source',lambda:code):
            result[k] = stack.enter_context(fork.runtime())
    return result


def packets():
    trace = {r['seed']:r for g in range(4)
             for r in run.play.sim.play.read(run.ROOT/'online'/f'part-{g}.json.gz')}
    for r in json.loads(start.DATA.read_text())['rows']:
        if 'params' not in r:
            continue
        z = trace[r['seed']]
        tape = z['trace'][r['cut']:][:r['length']]
        o = tape[r['lock']]
        r['response'] = o['choice']['body']
        r['time'] = r['lock']+o['choice']['h']
        r['incoming'] = o['opening']['rise']/o['opening']['ratio']
        r['update'] = next(((j,j+t['choice']['h'],t['choice']['ratio'])
            for j,t in enumerate(tape) if t['choice'] and t['effect']['n']==1 and t['effect']['request']
            and t['effect']['ratio'] is not None),None)
        r['ticks'] = sum(t['choice'] is not None and t['choice']['alpha'] is not None for t in tape)
        r['offer'] = z['offer']
        yield r


def actions(r,w):
    u = practice.parent.prior.act(r,w,.55,r['time'],r['update'])
    o = np.asarray(r['params'][110:115])
    dv = np.diff(u,axis=1,prepend=np.broadcast_to(o,(len(u),1,5)))
    assert abs(dv).max()<=8 and abs(u-o).max()<=34 and abs(u).max()<=34
    return u


def power(out):
    return np.cumprod((out[:,1:4,0]>.05)&(out[:,1:4,1]>=.045),axis=1).sum(axis=1)


def counts(scores):
    a = np.array(scores)
    return dict(hits=a.sum(axis=0).tolist(),second=(a>0).sum(axis=0).tolist(),
                pairs=(a>1).sum(axis=0).tolist(),triples=(a>2).sum(axis=0).tolist(),
                gains=np.maximum(0,a-a[:,:1]).sum(axis=0).tolist(),
                losses=np.maximum(0,a[:,:1]-a).sum(axis=0).tolist())


def main():
    t = process_time()
    ref = ROOT.parent/'cl1370_repeat_loss/results.json'
    base = json.loads(practice.MODEL.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',practice.MODEL,ref,*map(Path,base['pins']),
             *map(Path,json.loads(ref.read_text())['pins'])}
    motors = dict(base['models'],smooth=json.loads(practice.pressure.MODEL.read_text())['models']['smooth'])
    w = np.array([m['w'] for m in motors.values()])
    rows = []
    with ExitStack() as stack:
        tests = plants(stack)
        for r in packets():
            u = actions(r,w)
            original = np.array(r['commands'][0])
            end = r['lock']+r['ticks']
            np.testing.assert_array_equal(u[0,:end],original[:end])
            batch = np.concatenate([original[None],u])
            p = r['params']
            out = {k:test(p,batch) for k,test in tests.items()}
            observed = r['checks'][0]
            np.testing.assert_allclose(out['same'][0,:len(observed)],observed,atol=1.e-7,rtol=0)
            common = [bool(np.array_equal(a,b)) for a,b in zip(out['lower'][:,0],out['higher'][:,0],strict=True)]
            rows.append(dict(seed=r['seed'],level=r['level'],offer=r['offer'],common=common,
                             runs={k:power(v).tolist() for k,v in out.items()}))
    stats = {}
    for level in run.LEVEL:
        group = [r for r in rows if r['level']==level]
        stats[level] = {}
        print(level,len(group),np.sum([r['common'] for r in group],axis=0))
        for k in DELTA:
            s = stats[level][k] = counts([r['runs'][k] for r in group])
            print(k,s['hits'],s['pairs'])
    d = dict(rows=rows,stats=stats,order=['observed',*motors],cpu=process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
