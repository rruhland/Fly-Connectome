"""CL1785. Compare motion on matched intervals at the first differing action."""
from pathlib import Path
import json
from time import process_time

import numpy as np

from . import rally_reuse_score as prior

ROOT = Path('artifacts/cl1785_timing_motion')
CREDIT = prior.ROOT/'credit.json'
WINDOWS = ('stroke','onset')


def intervals(p,q,first,leg):
    contact = [r['placements']['delivered'][leg]['near_contact'] for r in (p,q)]
    end = min([len(p['actions']),len(q['actions'])]+[r['step'] for r in contact if r])
    assert first+4<=end
    return {'stroke':(first,end),'onset':(max(0,first-2),min(first+8,end))}


def clip(p,span):
    a,b = span
    return dict(points=[dict(obs=p['obs'][a:b],actions=p['actions'][a:b])])


def motion(games):
    with np.errstate(invalid='ignore'):
        m = prior.motion(games)
    for key,d in m.items():
        v = [np.diff([o[2] for o in g['points'][0]['obs']],axis=0)*60 if key=='measured'
             else np.array(g['points'][0]['actions'])[:,:5] for g in games]
        dd = np.vstack([np.diff(x,n=2,axis=0)*3600 for x in v])
        rms = np.sqrt((dd*dd).mean(0))
        d.update(by_axis=rms.tolist(),absolute=float(np.sqrt(np.mean(rms**2))))
        if not d['rms']:
            assert not d['absolute']
            d['jerk'] = None
        else:
            np.testing.assert_allclose(d['absolute'],d['jerk']*d['rms'],rtol=1.e-8,atol=1.e-12)
    return m


def run(games,records,data,role):
    keys = [role,'update']
    bucket = {win:{k:[] for k in keys} for win in WINDOWS}
    rows = []
    lookup = {(d['panel'],d['i']):d for d in data['first']}
    for (panel,i),g in games.items():
        a = prior.compare(g['update'],g[role])
        if a['first'] is None:
            continue
        assert all(len(g[r]['points'])==1 for r in keys)
        pts = {r:g[r]['points'][0] for r in keys}
        end = intervals(*pts.values(),a['first'],a['leg'])
        metrics = {}
        for win in WINDOWS:
            metrics[win] = {}
            for k,p in pts.items():
                sample = clip(p,end[win])
                bucket[win][k].append(sample)
                metrics[win][k] = motion([sample])
        row = dict(panel=panel,index=i,card=pts[role]['card']['id'],interval=end,compare=a,motion=metrics)
        if role=='fixed':
            lesson = [records[(panel,i),k]['lessons'][a['leg']-1] for k in keys]
            assert lesson[0]['target']==lesson[1]['target']
            assert lesson[0]['packet']==lesson[1]['packet']
            assert lesson[0]['early']!=lesson[1]['early']
            rec = lookup[panel,i]
            assert a==rec['compare']
            truth = float(np.linalg.norm(lesson[0]['target']))
            assert abs(truth-rec['truth'])<1.e-12
            row.update(early=lesson[1]['early'],right=bool(lesson[1]['early']==(truth>data['limit'])))
        rows.append(row)
    pooled = {win:{r:motion(batch) for r,batch in by.items()} for win,by in bucket.items()}
    full = {k:motion([game[k] for game in games.values()]) for k in keys}
    return dict(rows=rows,pooled=pooled,full=full)


def main():
    data,files = prior.complete.load()
    files.update([Path(__file__),ROOT/'PROTOCOL.md',Path(prior.__file__),CREDIT,
                  *map(Path,data['pins'])])
    credit = json.loads(CREDIT.read_bytes())
    games,records = prior.integrate(data)
    result = {k:run(games,records,credit,k) for k in ('original','fixed')}
    result.update(cpu=process_time(),pins=prior.screen.pins(files))
    with (ROOT/'results.json').open('x') as f:
        json.dump(result,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
