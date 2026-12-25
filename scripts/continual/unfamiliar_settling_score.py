"""CL1056. Freeze all forecast choices before replaying new sessions."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import unfamiliar_settling as run,play_settling as prediction
from .unfamiliar_settling import ROOT,ROLES,sim
from .play_settling import test,novel,score,load


def verify(g):
    start = process_time()
    truth = []
    blade = test.audit.blade
    def capture(w):
        truth.append(test.windows(w))
        return blade(w)
    with run.study(),patch.object(test.audit,'blade',capture):
        items,_ = test.standard.replay.verify(g,ROLES,novel.parent.forecast)
    records = sim.play.read(run.path(g))
    model = novel.startup(records)['response']
    data,metrics = {},[]
    for (_,r,h),v,t in zip(items,truth,records,strict=True):
        assert r['seed']==t['seed'] and abs(v[0]['path']-r['recovery']['blade']['path'])<1.e-7
        data[r['seed']] = dict(actual=v)
        assert all(a['issued']==t['prefix']['origin'] for a in t['trace'][:15])
        if h is None:
            assert not r['allowed'] and not r['wrote']
        else:
            assert r['write'] is None or r['write']>=0
            metrics.append(r)
    assert len(metrics)==10 and len(data)==11
    return data,metrics,prediction.history(records,model),process_time()-start


def second_rise(rows,k):
    out = []
    for r in rows:
        i = test.delay(r,k)
        if i is None or r['actual'][i]['flag']:
            continue
        if any(m['flag'] for m in r['actual'][i+1:]):
            out.append(r['seed'])
    return out


def main():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(run.__file__),Path(novel.__file__),
             Path(prediction.__file__),Path(run.original.__file__),*[run.path(g) for g in range(4)]}
    for m in (prediction,novel):
        old = load(m.ROOT/'results.json',files)
        files.update(map(Path,old['pins']))
    with ProcessPoolExecutor(4) as pool:
        truth,metrics,models,cpu = zip(*pool.map(verify,range(4)))
    rows = []
    for g in range(4):
        records = sim.play.read(run.path(g))
        # Reconstitute the startup predictor independently before comparison.
        taps = test.impulses(records[0]['warm'])
        for r in records:
            q = [t['encoder'][1:4] for t in r['prefix']['prep']]+[t['encoder'] for t in r['trace'][:13]]
            u = [t['issued'][1:4] for t in r['prefix']['prep']+r['trace'][:12]]
            base = models[g][0]['initial']
            truth[g][r['seed']]['values'] = dict(own=[test.risk(q[:31+i],u[:30+i],taps,base)
                                                       for i in range(13)])
        rows.extend(prediction.assess(records,models[g],models[(g+2)%4],truth[g]))
    result = prediction.grade(rows)
    rise = {k:second_rise(rows,k) for k in prediction.ROLES}
    play = novel.full.summary(sum(metrics,[]))
    data = dict(rows=rows,metrics=result,play=play,rise=rise,
                now=[r['seed'] for r in rows if r['actual'][0]['flag']],
                cpu=sum(cpu)+process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):
                score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(data['cpu'],result,rise,data['now'],play)


if __name__=='__main__':
    main()
