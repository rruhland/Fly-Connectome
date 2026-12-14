"""CL019. One-pass forecasts from public camera tracks. Independent truth joins last."""
from pathlib import Path
from time import process_time
import json
import numpy as np

from . import early_warning as archive, flight_memory as m
from .early_warning import digest, read

ROOT = Path('artifacts/cl019_flight_memory')
MODES = ('carry','bias','frozen','cold','reset','wins','faults','wrong')


def streams():
    for f in archive.FOLDERS:
        root = Path('artifacts')/f/'online'
        for i in range(len(read(root/'fixed.json')['files'])):
            path = root/f'fixed-{i:02}.json.gz'
            for j,p in enumerate(read(path)['points']):
                for k,w in enumerate(p['windows'][1:], 1):
                    credit = p['credit'][k]
                    ticks = w['ticks']
                    t = next(l for l,x in enumerate(ticks) if x['x'] and x['x'][1]<=m.Y)
                    assert 0 < t and w['t']+t <= credit['t']
                    assert k+1 == len(p['windows']) or credit['t'] < p['windows'][k+1]['t']
                    now = ticks[0]['x']
                    info = dict(panel=f[:6], file=str(path), point=j, leg=k, launch=p['card']['id'],
                                paid=credit['legal'], fast=now[4]<=-4, index=t,
                                descending=ticks[t]['x'][5]<0)
                    yield info, w['pre'][-2]['x'], now, ticks[t-1]['x'], ticks[t]['x']


def forecasts():
    pins, original = archive.load()
    models = {k:m.Residual(1 if k=='bias' else 14) for k in MODES}
    prior, rows = [], []
    for i, ((info,older,now,a,b), old) in enumerate(zip(streams(),original,strict=True)):
        assert (info['panel'],info['launch'],info['leg'],info['paid']) == (
            old.panel,old.launch,old.leg,old.outcome)
        warm = i<61
        if i == 61:
            for j,(key,_) in enumerate(prior):
                models['wrong'].observe(key, prior[j-1][1])
        if info['leg']==1 or i==61:
            models['reset'] = m.Residual(14)
        base, key = m.features(older,now)
        keys = {k:key[:1] if k=='bias' else key for k in models}
        pred = {k:(base + model.predict(keys[k])).tolist() for k,model in models.items()}
        pred.update(straight=m.project(now,0.)[0].tolist(),drag=base.tolist())
        # The future camera target enters only after all predictions for this shot.
        target = m.crossing(a,b,info['index'])
        if warm:
            prior.append((key, target-base))
        else:
            rows.append(dict(**info, predicted=pred, optical=target.tolist(),
                             trained={k:md.count for k,md in models.items()}))
        for k,md in models.items():
            if (warm and k in ('wrong','reset','cold')) or (not warm and k=='frozen'):
                continue
            if (k=='faults' and info['paid']) or (k=='wins' and not info['paid']):
                continue
            md.observe(keys[k],target-base)
    return rows, pins


def evaluate(rows, target):
    modes = list(rows[0]['predicted'])
    err = np.array([[r['predicted'][k] for k in modes] for r in rows])-np.array(
        [r[target] for r in rows])[:,None,:]
    distance = np.linalg.norm(err,axis=2)*1000
    launch = np.array([r['launch'] for r in rows])
    groups = {'all':np.ones(len(rows),bool)}
    for key in ('fast','paid','descending'):
        groups[key] = np.array([r[key] for r in rows])
        groups['other_'+key] = ~groups[key]
    for panel in ('tt2280','tt2290'):
        groups[panel] = np.array([r['panel']==panel for r in rows])
    for i in range(0,len(rows),6):
        groups['block_'+str(i//6)] = np.arange(len(rows))//6==i//6
    summary = {name:dict(n=int(mask.sum()), mean=dict(zip(modes,distance[mask].mean(0).tolist())))
               for name,mask in groups.items() if mask.any()}
    by_axis = dict(zip(modes, (np.abs(err).mean(0)*[1000.,1000.,250.]).tolist()))
    gain = distance-distance[:,modes.index('carry'),None]
    worst = np.min([gain[launch!=v].mean(0) for v in set(launch)],axis=0)
    leave = dict(zip(modes, worst.tolist()))
    a = summary['all']['mean']
    simple = ('drag','straight')
    ok = all(a['carry'] <= min(.8*a[k],a[k]-5.) for k in simple)
    ok &= all(a['carry'] < a[k] for k in ('bias','cold','wrong'))
    ok &= all(summary[g]['mean']['carry'] < summary[g]['mean'][k]
              for k in simple for g in ('tt2280','tt2290','fast'))
    update = all(leave[k] > 0 and a['carry']<a[k] for k in ('frozen','wins','faults'))
    return dict(groups=summary,mae_mm_mm_ms=by_axis,min_leave_one_launch=leave,
                advance=ok, update=update)


def report():
    rows,pins = forecasts()
    ref = read(ROOT/'referee.json')
    for f in (ROOT/'PROTOCOL.md',ROOT/'referee.json',Path(__file__),Path(m.__file__),Path(archive.__file__)):
        pins[str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    assert ref['code'] == digest(Path(__file__).with_name('flight_replay.py'))
    assert ref['plan'] == digest(ROOT/'PROTOCOL.md')
    assert ref['inputs'].items() <= pins.items()
    for r,v in zip(rows,ref['rows'],strict=True):
        assert all(r[k]==v[k] for k in ('file','point','leg')) and not v['impacts']
        r['native'] = v['target']
    scores = {k:evaluate(rows,k) for k in ('optical','native')}
    return dict(rows=rows,pins=pins,scores=scores,advance=all(d['advance'] for d in scores.values()),
                updates=all(d['update'] for d in scores.values()))


if __name__ == '__main__':
    start = process_time()
    result = report()
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['advance'],result['updates'],process_time()-start)
    for target, d in result['scores'].items():
        print(target,d['advance'],d['update'])
        for name,r in d['groups'].items():
            if not name.startswith('block'):
                print(name,r['n'],np.round(list(r['mean'].values()),2))
