"""CL1360. Same observed arm response, different extrapolation beyond prior commands."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import residual_motion_score as replay, coast_play as player
from . import hold_forecast as logs
from .cross_axis import STEP

ROOT = Path('artifacts/cl1360_command_overlap')
SPAN = 3


def windows(u):
    x = np.asarray(u)
    before = np.concatenate([np.zeros((SPAN,3)),x])
    du = np.diff(before,axis=0)
    history = np.lib.stride_tricks.sliding_window_view(du,SPAN,axis=0)
    return x-before[:-SPAN],history.reshape(len(x),-1)


def limits(commands):
    delta = np.vstack([windows(u)[0] for u in commands])
    return delta.min(axis=0),delta.max(axis=0)


def saturate(u,bounds):
    """A simulated internal reference. Never changes the command sent by a player."""
    x = np.asarray(u,float)
    if x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all():
        raise ValueError('Need three finite requested changes')
    y = np.zeros((len(x)+SPAN,3))
    lo,hi = bounds
    for i,z in enumerate(x):
        y[i+SPAN] = np.clip(z,y[i]+lo,y[i]+hi)
    return y[SPAN:]


def support(u,bounds,examples):
    delta,x = windows(u)
    out = (delta<bounds[0])|(delta>bounds[1])
    active = x[np.any(x!=0,axis=1)]
    close = np.any(np.max(abs(active[:,None,:]-examples[None,:,:]),axis=2)<=2,axis=1)
    return dict(n=len(x),active=len(active),near=int(close.sum()),outside=int(out.any(axis=1).sum()),
                axes=out.sum(axis=0).tolist(),first=bool(out[:3].any()))


def active(panel,files):
    for g in range(4):
        p = player.ROOT/panel/f'part-{g}.json.gz'
        files.add(p)
        with gzip.open(p) as f:
            for r in json.load(f)[:8]:
                tape = [t for t in r['trace'] if t['started'] and not t['stopped']]
                if tape:
                    origin = np.array(r['prefix']['origin'][1:4])
                    yield r['seed'],(np.array([t['issued'][1:4] for t in tape])-origin)/STEP


def compare(test,r,memories,model,weights,choice,bounds):
    captured = []
    def save(p,u):
        captured.append(u.copy())
        return test(p,u)
    base = replay.evaluate(save,r,memories,model,weights,choice)
    original, = captured
    filtered = original.copy()
    offset = np.array(r['params'][111:114])
    for a,b in zip(filtered,original,strict=True):
        a[:,1:4] = offset+saturate(b[:,1:4]-offset,bounds)
    out = dict(actual=base['runs'],affected=(original!=filtered).any(axis=(1,2)).tolist())
    for key,branch in [('full',filtered),('half',.5*(filtered+original))]:
        hit = test(r['params'],branch)
        win = np.cumprod((hit[:,1:4,0]>.05)&(hit[:,1:4,1]>=.045),axis=1)
        out[key] = win.sum(axis=1).tolist()
    return dict(seed=r['seed'],level=r['level'],**out)


def summarize(rows):
    actual = np.array([r['actual'] for r in rows])
    out = dict(affected=np.sum([r['affected'] for r in rows],axis=0).tolist())
    for k in ('actual','half','full'):
        a = np.array([r[k] for r in rows])
        out[k] = dict(hits=a.sum(axis=0).tolist(),pairs=(a>=2).sum(axis=0).tolist(),
                      gains=np.maximum(a-actual,0).sum(axis=0).tolist(),
                      losses=np.maximum(actual-a,0).sum(axis=0).tolist())
    return out


def main():
    start = process_time()
    files = {Path(__file__),Path(logs.__file__),ROOT/'PROTOCOL.md'}
    for src in (replay.run.ROOT/'results.json',player.ROOT/'results.json'):
        files.update({src,*map(Path,json.loads(src.read_text())['pins'])})
    raw = logs.recorded()
    recordings = [np.rint(np.array([u for t,u,q in tape])/STEP) for _,tape in logs.read(StringIO(raw))]
    assert len(recordings)==18
    bounds = limits(recordings)
    for u in recordings:
        np.testing.assert_array_equal(u,saturate(u,bounds))
    evidence = {}
    for source,ref in [('all',recordings),('last',recordings[-8:])]:
        examples = np.vstack([windows(u)[1] for u in ref])
        examples = examples[np.any(examples!=0,axis=1)]
        evidence[source] = {}
        for name in ['online','base']:
            rows = [dict(seed=k,**support(u,limits(ref),examples)) for k,u in active(name,files)]
            total = {k:int(sum(r[k] for r in rows)) for k in ('n','active','near','first','outside')}
            total['axes'] = np.sum([r['axes'] for r in rows],axis=0).tolist()
            total['any'] = sum(r['outside']>0 for r in rows)
            evidence[source][name] = dict(total=total,rows=rows,bounds=np.array(limits(ref)).tolist())
            print(source,name,total)
    weights = np.array(json.loads(replay.run.MODEL.read_text())['w'])[None]
    model = np.array(json.loads(replay.run.base.MODEL.read_text())['motor']['one'])[None]
    choice = json.loads(replay.baseline.MODEL.read_text())
    reference = json.loads((replay.run.ROOT/'results.json').read_text())
    groups = {k:[] for k in replay.PANELS}
    with replay.newer.fork.runtime() as test:
        for name,r,m in replay.packets(files):
            row = compare(test,r,m,model,weights,choice,bounds)
            saved = reference['groups'][name][len(groups[name])]
            assert row['seed']==saved['seed'] and row['actual']==saved['runs']
            groups[name].append(row)
    stats = {k:summarize(z) for k,z in dict(groups,all=sum(groups.values(),[])).items()}
    print(replay.MODES,stats['all'])
    d = dict(groups=groups,stats=stats,support=evidence,modes=replay.MODES,source=logs.SOURCE,
             digest=sha256(raw.encode()).hexdigest(),cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
