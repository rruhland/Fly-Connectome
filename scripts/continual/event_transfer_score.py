"""CL179. Freeze cross-modal memory before distinct trajectories. Use masks for scoring only."""
from pathlib import Path
from time import process_time

import numpy as np

from . import event_pairs as pairs, event_transfer as fit
from .event_pairs import ROOT, TRAIN, TEST, digest, _read, _write, proxy


def acquire(data):
    teacher, shift = fit.Teacher(), fit.Teacher()
    counts, bank = [], {}
    for game in TRAIN:
        d = data[game]
        for e,center in zip(d['events'][:,0],d['xy'][:,0],strict=True):
            xy,f,_ = fit.patches(e)
            teacher.observe(xy,f,center)
            shift.observe(xy,f,(center+[e.shape[1]/2,0])%e.shape[::-1])
        counts.append([teacher.n,shift.n])
        if game == TRAIN[0]:
            bank['one'] = teacher.read()
    bank.update(three=teacher.read(),shift=shift.read())
    return bank, counts


def frame(e, center, mask, bank):
    packet = fit.patches(e)
    locations = fit.locate(packet,bank)
    locations['bipolar'] = proxy.polarity_proposal(e,11)
    locations['rgb'] = center.tolist() if np.isfinite(center).all() else None
    locations['fusion'] = locations['rgb'] or locations['three']
    pixels = np.argwhere(mask)[:,::-1]
    outcomes = {k:proxy.near_ball(v,pixels,8) for k,v in locations.items()}
    supported = any(proxy.near_ball(v,pixels,8) for v in packet[0])
    return dict(visible=bool(len(pixels)), support=supported, proposals=locations, hit=outcomes)


def summary(rows):
    def count(k):
        right = sum(r['hit'][k] for r in rows)
        total = sum(r['proposals'][k] is not None for r in rows)
        return dict(hits=right,wrong=total-right,
                    gains=sum(r['hit']['three'] and not r['hit'][k] for r in rows),
                    losses=sum(r['hit'][k] and not r['hit']['three'] for r in rows))
    return dict(n=len(rows),visible=sum(r['visible'] for r in rows),support=sum(r['support'] for r in rows),
                methods={k:count(k) for k in rows[0]['hit']})


def evaluate(data,bank,pose):
    rows = []
    for game in TEST:
        d = data[game]
        high = d['rotation'] > np.median(d['rotation'])
        for i,tick in enumerate(d['tick']):
            r = frame(d['events'][i,pose],d['xy'][i,pose],d['mask'][i,pose],bank)
            rows.append(dict(r,game=game,high=bool(high[i]),tick=int(tick)))
    overall = summary(rows)
    games = [summary([r for r in rows if r['game']==g]) for g in TEST]
    high = summary([r for r in rows if r['high']])
    def diff(x,k):
        return x['methods']['three']['hits']-x['methods'][k]['hits']
    controls = ('simple','bipolar')
    best = min(controls,key=lambda k:diff(overall,k))
    passed = (min(diff(overall,k) for k in (*controls,'shift'))>=5 and
              sum(diff(g,best)>0 for g in games)>=3 and diff(high,best)>0)
    return dict(overall=overall,high=high,games=games,passed=passed,best=best,rows=rows)


def report():
    files = {Path(k.__file__) for k in (pairs,fit,proxy)}
    files.add(Path(__file__))
    cpu = 0.
    data, launches, commands = {}, [], 0
    for g in TRAIN+TEST:
        path = ROOT/f'pairs-{g}.npz'
        meta = path.with_suffix('.json')
        files.update([path,meta])
        log = _read(meta)
        assert all(digest(k)==v for k,v in log['pins'].items())
        launches.append(log['launch'])
        commands += log['commands']
        cpu += log['cpu']
        with np.load(path) as f:
            data[g] = dict(f)
    assert len(set(launches))==len(data)==8
    start = process_time()
    bank, counts = acquire(data)
    assert not any(fit.locate(fit.patches(np.zeros((288,384),np.int8)),bank).values())
    panels = [evaluate(data,bank,pose) for pose in (0,1)]
    overlap = {k:sum(a['hit'][k] and b['hit'][k] for a,b in zip(*[p['rows'] for p in panels],strict=True))
               for k in panels[0]['overall']['methods']}
    return dict(launches=launches,commands=commands,render_cpu=cpu,score_cpu=process_time()-start,
                updates=counts,panels=panels,overlap=overlap,passed=all(p['passed'] for p in panels),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['updates'],r['commands'],r['render_cpu'],r['score_cpu'],r['overlap'])
    for p in r['panels']:
        print(p['passed'], p['overall'],p['high'])
        print([[g['n'],g['visible'],g['support'],*[v['hits'] for v in g['methods'].values()]] for g in p['games']])
