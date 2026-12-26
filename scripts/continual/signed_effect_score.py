"""CL1453. Paired physical measurements on the histories archived by CL1439."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import signed_effect as model, sliding_impact as fork, spin_prefix as source
from .renew_lift_score import PANELS

ROOT = Path('artifacts/cl1453_signed_effect')


@contextmanager
def read_speed():
    # The blade is driven by the arm. Record it even after the ball has left.
    src = fork.source()
    start,end = src.index('double gap0='),src.index('face=next; n0=n;')
    instrument = src[:start]+'''
            if(k==22 && j<limit){
                double *row=hits+5*j;
                row[0]=base[2]; row[1]=next[2]; row[2]=n[1];
                row[3]=(s.at+j+f)/30; row[4]=flex;
            }
            '''+src[end:]
    with patch.object(fork,'source',lambda:instrument),fork.runtime() as sim:
        yield sim


def actions(u,j,d,origin,end,limits,release):
    """The comparator keeps either references or increments after this read."""
    x = u.copy()
    x[j,1:4] += d
    low,high = np.maximum(-34,origin-34),np.minimum(34,origin+34)
    if (x[j,1:4]<low).any() or (x[j,1:4]>high).any():
        return None,'position'
    if not release:
        for i in range(j+1,end):
            x[i,1:4] = np.clip(x[i-1,1:4]+u[i,1:4]-u[i-1,1:4],low,high)
        x[end:,1:4] = x[end-1,1:4]
    elif j+1>=end:
        return None,'expiry'
    v = np.diff(x[:,1:4],axis=0)
    if np.max(abs(v))>8:
        return None,'step'
    # Verify affected changes in step, preserving the original clipping elsewhere.
    da = np.diff(v,axis=0)
    changed = da!=np.diff(u[:,1:4],n=2,axis=0)
    if ((abs(da[:end-2])>limits[2:,None])&changed[:end-2]).any():
        return None,'acceleration'
    assert np.array_equal(x[:j],u[:j]) and np.all(abs(x)<=34)
    return x,None


def run_length(h):
    return int(np.cumprod((h[1:,0]>.05)&(h[1:,1]>=.045)).sum())


def points(r,row,history):
    history.begin()
    np.testing.assert_allclose(history.between.reshape(3,8)[:,:3].sum(1),row['local_body'],atol=1e-10,rtol=0.)
    seen = set()
    for i,t in enumerate(row['trace']):
        if not t['started']:
            continue
        history.observe(t['encoder'])
        when = model.deadline(t['effect'],t['obs']['now']) if t['choice'] else None
        if when and when[0] not in seen:
            k,h = when
            seen.add(k)
            yield dict(contact=k,h=h,j=i-r['cut'],predicted={s:history.effect(h,s=='reference')
                                                               for s in ('reference','increment')})
        history.accept(np.subtract(t['issued'][1:4],row['prefix']['origin'][1:4]))


def branch(sim,speed,r,row,point):
    j,h,k = point['j'],point['h'],point['contact']
    u = np.array(r['commands'][0])
    p = r['params']
    assert j>=2 and j<r['length']
    end = r['length']
    tr = row['trace'][r['cut']:][:end]
    limits = np.array([4 if t['choice'] and t['choice']['period'] is not None else 7 for t in tr])
    edits,blocked,tape = [],{},[u]
    for style in ('reference','increment'):
        for d in (-1,1):
            x,reason = actions(u,j,d,np.array(p[111:114]),end,limits,style=='reference')
            if x is None:
                blocked[style+str(d)] = reason
                continue
            z = j+int(h)
            want = u[j:z+1,1:4]+d
            clipped = style=='increment' and not np.array_equal(x[j:z+1,1:4],want)
            edits.append(dict(style=style,d=d,clipped=clipped))
            tape.append(x)
    out = sim(p,tape)
    np.testing.assert_allclose(out[0,out[0,:,3]>0],r['checks'][0],rtol=0.,atol=1e-7)
    # End of interval j+l minus start of that interval.
    l = j+int(h)
    blade = speed(p,tape,limit=l+1)
    rate = (blade[:,l,:2]-blade[:,l-1,:2])*30000
    assert abs(blade[0,l-1,3]-(tr[j]['obs']['now']+int(h)/30))<1e-9
    for i,e in enumerate(edits,1):
        diff = rate[i]-rate[0]
        v0,v = out[[0,i],k-1]
        e.update(base=diff[0],blade=diff[1],run=run_length(out[i]),touched=bool(v[3]),
                 lift=1000*(v[0]-v0[0]) if min(v0[3],v[3])>0 else None)
    return dict(**point,seed=r['seed'],offer=r['offer'],group=r['group'],edits=edits,blocked=blocked,
                run=run_length(out[0]),touch=bool(out[0,k-1,3]))


def stats(points,style):
    import collections
    pairs = [(r,e) for r in points for e in r['edits'] if e['style']==style]
    blocks = collections.Counter(v for r in points for k,v in r['blocked'].items() if k.startswith(style))
    pairs2 = [r for r in points if sum(e['style']==style for e in r['edits'])==2]
    out = dict(tried=2*len(points),usable=len(pairs),both=len(pairs2),blocked=blocks,
               clipped=sum(e['clipped'] for r,e in pairs),
               gained=[[r['seed'],r['contact'],e['d']] for r,e in pairs if e['run']>r['run']],
               lost=[[r['seed'],r['contact'],e['d']] for r,e in pairs if e['run']<r['run']],
               recovered=sum(e['touched'] and not r['touch'] for r,e in pairs),
               missed=sum(not e['touched'] and r['touch'] for r,e in pairs))
    for field in ('base','blade','lift'):
        valid = [(r,e) for r,e in pairs if e[field] is not None]
        if not valid:
            continue
        y = np.array([e[field] for r,e in valid])
        pred = np.array([np.array(r['predicted'][style])*e['d'] for r,e in valid])
        use = abs(y)>=2
        out[field] = dict(n=len(y),eligible=int(use.sum()),median=float(np.median(abs(y))),zero=float(abs(y).mean()),
                          mae=abs(y[:,None]-pred).mean(0).tolist(),correct=(pred[use]*y[use,None]>0).sum(0).tolist())
    return out


def main():
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(model.__file__),Path(fork.__file__),fork.sim.CPP,
             fork.CONTACT,model.arm.PRIOR,Path(model.arm.__file__),Path(model.arm.__file__).with_name('cross_axis.py'),
             Path(model.arm.__file__).with_name('opening_replay.py')}
    rows = []
    with fork.runtime() as sim,read_speed() as speed:
        for panel,folder in PANELS.items():
            path = source.ROOT/(panel+'.json')
            files.add(path)
            captured = json.loads(path.read_text())['rows']
            for g in range(4):
                history = model.History()
                path = folder/'vision'/'local'/f'part-{g}.json.gz'
                files.add(path)
                batch = json.loads(gzip.decompress(path.read_bytes()))
                for r,raw in zip(captured[g*8:g*8+8],batch[:8],strict=True):
                    assert r['seed']==raw['seed']
                    for point in points(r,raw,history):
                        rows.append(dict(panel=panel,**branch(sim,speed,r,raw,point)))
    summary = {}
    for name,group in dict(all=rows,first=[r for r in rows if r['offer']==0],
                           later=[r for r in rows if r['offer']],second=[r for r in rows if r['contact']==2],
                           third=[r for r in rows if r['contact']==3],
                           **{p:[r for r in rows if r['panel']==p] for p in PANELS}).items():
        summary[name] = {s:stats(group,s) for s in ('reference','increment')}
        print(name,len(group),[x['usable'] for x in summary[name].values()])
    out = dict(order=model.ORDER,rows=rows,summary=summary,cpu=process_time()-begin,
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
