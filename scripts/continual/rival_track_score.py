"""CL611. Predict the later public pan direction with strictly prior games."""
from pathlib import Path
from time import process_time
import json
import sys
import numpy as np
from . import rival_track as job,opponent_pixels_score as old
from .rival_track import ROOT,roster,eye,ready_set,digest

ROLES = ('ball','combined','shuffle','frozen')


def read(files):
    rows = []
    cpu = 0.
    for i in range(4):
        path = ROOT/f'part-{i}.json.gz'
        files.add(path)
        d = roster.worker._read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        saved = {(r['game'],r['leg']):r for r in d['rows']}
        for game,p,commands in roster.points(i,files):
            for a in ready_set.observed(p,commands):
                r = saved.pop((game,a['leg']))
                assert a['first']==r['first'] and a['uid']==r['launch']
                assert tuple(s['t'] for s in r['seq'])==job.exposures(a['first'])
                deadline = a['first']-8
                track = [x for t,(_,x,*_) in enumerate(p['obs']) if t<=deadline and x is not None]
                assert track
                x = np.array(track[-1][:6])
                f = next(v['choice']['f'] for j,v in commands.values() if j==r['leg'])
                rows.append(dict(panel=i//2,game=game,uid=a['uid'],leg=a['leg'],
                    ball=np.r_[x,x-np.array(track[max(0,len(track)-5)][:6])],
                    visual=eye.features([s['pixels'] for s in r['seq']]),
                    costs=[s['ns'] for s in r['seq']],target=np.array([f[0],f[5]])))
        assert not saved
    return sorted(rows,key=lambda r:(r['panel'],r['game'],r['leg'])),cpu


def forecasts(past,row):
    y = np.stack([r['target'] for r in past])
    base = np.stack([r['ball'] for r in past])
    alone = old.predict([base],y,[row['ball']])
    valid = [i for i,r in enumerate(past) if r['visual'] is not None]
    if not valid or row['visual'] is None:
        return alone,alone,alone
    visual = np.stack([past[i]['visual'] for i in valid])
    def add(view):
        return old.predict([base[valid],view],y[valid],[row['ball'],row['visual']])
    return alone,add(visual),add(np.random.default_rng(611).permutation(visual))


def counts(rows,role):
    actual,pred = (np.array([r[k] for r in rows]) for k in ('target',role))
    low,flag = actual[:,1]<-.7,pred[:,1]<-.7
    return dict(n=len(rows),lateral=float(np.abs(pred[:,0]-actual[:,0]).mean()),
                errors=int(((pred[:,0]>0)!=(actual[:,0]>0)).sum()),steep=int(low.sum()),
                recalled=int((flag&low).sum()),false_alarms=int((flag&~low).sum()))


def report():
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(job.__file__),Path(old.__file__),Path(eye.__file__)}
    all_rows,cpu = read(files)
    assert len(all_rows)==140
    bank = [r for r in all_rows if r['panel']==0 and r['game']<12]
    results = []
    for p in all_rows[len(bank):]:
        earlier = [r for r in all_rows if (r['panel'],r['game'])<(p['panel'],p['game'])]
        assert all(s['uid']!=p['uid'] for s in earlier)
        a,b,c = forecasts(earlier,p)
        frozen = forecasts(bank,p)[1]
        results.append(dict(panel=p['panel'],game=p['game'],uid=p['uid'],leg=p['leg'],
               visible=p['visual'] is not None,target=p['target'].tolist(),n=len(earlier),
               **{k:v.tolist() for k,v in zip(ROLES,(a,b,c,frozen))}))
    summary = {}
    for panel in ('all',0,1):
        subset = [r for r in results if panel=='all' or r['panel']==panel]
        stats = {k:counts(subset,k) for k in ROLES}
        summary[str(panel)] = stats
        print(panel,sum(r['visible'] for r in subset),stats)
    passed = all(summary[t]['combined'][k]<summary[t][r][k]
                 for t in ('all','1') for r in ('ball','shuffle') for k in ('errors','lateral'))
    latency = np.percentile(np.array([r['costs'] for r in all_rows])/1.e6,[50,99]).tolist()
    result = dict(training=len(bank),visible=sum(r['visual'] is not None for r in all_rows),
                  rows=results,summary=summary,passed=passed,latency_ms=latency,cpu=cpu+process_time()-begin,
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    print(len(bank),result['visible'],passed,latency,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
