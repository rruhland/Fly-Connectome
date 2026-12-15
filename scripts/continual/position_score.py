"""CL224. Compare two public interfaces on identical earned arrivals."""
from pathlib import Path
from time import process_time
import numpy as np
from . import position_trials as job, arrival_score as score
from .position_trials import ROOT,digest,_write
from .far_cue import _read


def change(y,baseline,launch):
    return dict(gain=np.flatnonzero(y&~baseline).tolist(),loss=np.flatnonzero(baseline&~y).tolist(),
                margin=score.advantage(y,baseline,launch))


def panel(slot,files):
    path = ROOT/f'trial-{slot}.npz'
    meta = path.with_suffix('.json')
    files.update([path,meta])
    log = _read(meta)
    assert all(digest(f)==v for f,v in log['pins'].items())
    with np.load(path) as data:
        r = dict(data)
    if slot>=2:
        assert not r['u'][:,1:,:2].any()
    assert np.all((r['approach'][:,:,18]!=1)|(r['tick'][:,None]<=60*r['approach'][:,:,0]-.125+1.e-8))
    valid = r['tick']>=0
    roles = log['roles']
    y = r['outcome']
    result = dict(n=len(y),labels=int(valid.sum()),launches=len(set(r['launch'])),players={},
                  cpu=log['cpu'],branches=int(len(y)*(len(roles)+2)+2*y[:,1:,0].sum()))
    for j,k in enumerate(roles):
        legal,stable = y[:,j,0],y[:,j].all(1)
        p = dict(legal=int(legal.sum()),stable=int(stable.sum()),hit=int((r['approach'][:,j,18]==1).sum()),
                 first=int(legal[0]),five=int(legal[:5].sum()),
                 vs={h:change(legal,y[:,i,0],r['launch']) for i,h in enumerate(roles)},
                 vs_stable={h:change(stable,y[:,i].all(1),r['launch']) for i,h in enumerate(roles)})
        if j:
            p['error'] = score.errors(r['forecast'][valid,j-1],r['target'][valid])
        result['players'][k] = p
    return r,result


def report():
    start = process_time()
    files = {Path(__file__),Path(score.__file__),Path(job.__file__),ROOT/'PROTOCOL.md'}
    rows,panels = zip(*(panel(slot,files) for slot in range(4)))
    for i in (0,1):
        a,b = rows[i],rows[i+2]
        for k in ('index','launch','lead'):
            np.testing.assert_array_equal(a[k],b[k])
        for k in ('outcome','approach','u'):
            np.testing.assert_array_equal(a[k][:,0],b[k][:,0])
        for k in ('frozen','drag','adapt'):
            z = panels[i+2]['players'][k]
            z['vs_delay'] = change(b['outcome'][:,list(panels[i+2]['players']).index(k),0],
                                   a['outcome'][:,list(panels[i]['players']).index('delay'),0],a['launch'])
    fused = [z['players'] for z in panels[:2]]
    pos = [z['players'] for z in panels[2:]]
    normal = all(z['frozen']['legal']>z['drag']['legal'] for z in fused) and sum(
        z['frozen']['stable']-z['stock']['stable'] for z in fused)>=0
    adapt = all(z['adapt']['legal']>=z['frozen']['legal']+2 and z['adapt']['stable']>=z['frozen']['stable']
                and z['adapt']['vs']['frozen']['margin']>0 for z in pos)
    faster = adapt and all(z['adapt']['legal']>max(z[h]['legal'] for h in ('analytic','cold')) for z in pos)
    return dict(fused=normal,adapt=adapt,faster=faster,panels=panels,
        branches=sum(z['branches'] for z in panels),cpu=sum(z['cpu'] for z in panels)+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    rec = report()
    _write(ROOT/'results.json',rec)
    print(rec['fused'],rec['adapt'],rec['faster'],rec['branches'],rec['cpu'])
    for p in rec['panels']:
        print(p['n'],p['launches'],p['labels'])
        for k,v in p['players'].items():
            vs = v['vs']['frozen']
            print(k,v['first'],v['five'],v['legal'],v['stable'],len(vs['gain']),len(vs['loss']),vs['margin'],
                  round(v['error']['median_mm'],1) if 'error' in v else '-')
