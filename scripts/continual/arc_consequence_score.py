"""CL1663. Held-camera contrasts with actual command receipts on every arm."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import arc_consequence as study
from .arc_consequence import ROOT, run, MODES, train, fork, law, ref, src, motor


def screen(play,sim,data,w):
    rows = []
    for hist in data:
        m = run.start(len(MODES))
        for e in hist:
            p = e['p'][0]
            x = study.adjust(e,w,MODES)
            u,q = play(p,e,x,m)
            motor.check_commands(e,u)
            y = sim(p,u,e['setup'])
            n = run.fit.prev.count(y,e['deadline'])
            r,k = e['r'],e['r']['start']
            if e['panel']=='switch':
                old = sim(p,e['tape'][None],e['setup'])[0]
                np.testing.assert_allclose(old[old[:,3]>0,:5],np.array(r['expected']).reshape(-1,5),
                                           atol=1.e-7,rtol=0)
            diff = (u!=u[:1]).any(2)
            index = np.where(diff.any(1),diff.argmax(1),-1)
            for j,t in enumerate(index):
                if t>=0:
                    assert t>=k
                    if r['offer']==0 and MODES[j] in ('wrong','carry','mean'):
                        np.testing.assert_array_equal(u[j],u[1])
            motion = [None if k is None else run.audit.motion(p,t,k,e['stop']) for t in u]
            rows.append(dict(seed=r['seed'],group=r['group'],offer=r['offer'],panel=e['panel'],
                 hits=n.tolist(),motion=motion,level=p[109],diff=index.tolist(),start=k,stop=e['stop'],
                 decisions=len(e['frames']),lead=[None if j<0 or y[0,1,3]==0 else
                        1000*(y[0,1,3]-(p[107]+j)/30) for j in index]))
    return rows


def summarize(rows):
    stats = {}
    a = np.array([r['hits'] for r in rows])
    for j,m in enumerate(MODES):
        n = a[:,j]
        delta = n-a[:,0]
        response = n-a[:,1]
        moves = [r['motion'][j] for r in rows if r['motion'][j]]
        lead = [r['lead'][j] for r in rows if r['lead'][j] is not None]
        stats[m] = dict(hits=int(n.sum()),reached=[int((n>=k).sum()) for k in range(1,4)],
            gained=int(delta.clip(min=0).sum()),lost=int((-delta).clip(min=0).sum()),
            early=int(sum(x>4000/30 for x in lead)),changes=sum(r['diff'][j]>=0 for r in rows),
            versus_reset=[(r['seed'],int(d)) for r,d in zip(rows,response,strict=True) if d],
            first=sum(r['hits'][j] for r in rows if r['offer']==0),
            blocks=[sum(r['hits'][j] for r in rows if r['offer']//2==i) for i in range(3)],
            measured_turns=sum(z['measured']['rapid'] for z in moves))
    return stats


def main():
    files,prior = study.setup()
    fit = ROOT/'fit.json'
    record = json.loads(fit.read_bytes())
    assert src.pins(list(map(Path,record['pins'])))==record['pins']
    files.extend([fit,Path(__file__)])
    w = np.repeat(np.array(record['w'])[None],len(MODES),axis=0)
    with run.runtime() as play,law.runtime(fork) as sim:
        rows = [r for group in ('screen','switch') for r in screen(play,sim,study.histories(files,prior,group),w)]
    assert len(rows)==72
    stats = {k:summarize([r for r in rows if r['panel']==k]) for k in ('constant','both','switch')}
    for k,s in stats.items():
        print(k,{j:z['hits'] for j,z in s.items()},s['carry']['versus_reset'])
    data = json.dumps(dict(rows=rows,stats=stats,cpu=ref.job.cpu(),pins=src.pins(files)),allow_nan=False)
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(data.encode(),mtime=0))


if __name__=='__main__':
    main()
