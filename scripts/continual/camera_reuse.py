"""CL1799. Optical memory reissued in temporal order with switches and restoration."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import side_realism as scene, side_response as model, side_mass as rule

ROOT = Path('artifacts/cl1799_camera_reuse')
ROLES = ('reset','carry','freeze','restart','no_area','no_curve','retrieve')
SCALE = np.array([12.,12.,12.,2.])


def measure(x,history,role):
    assert role in ROLES
    previous = [] if role=='reset' else list(history)
    if role=='retrieve':
        def distance(item):
            return float(np.linalg.norm((np.array(x['key'])-item['key'])/SCALE))
        previous = sorted(previous,key=distance)[:4]
    cost = x['w']
    if not x['count'] and previous and role!='no_curve':
        cost = np.sum([y['w'] for y in previous],axis=0)
    idx = int(np.argmin(cost))
    samples = x['bank'][idx]
    local = bool(samples)
    if not local and role!='no_area':
        samples = [a for y in previous for a in y['bank'][idx]]
    area = float(np.median(samples)) if samples else None
    mark = x['marks'][idx]
    accepted = rule.consistent(mark,x['key'][3],area)
    return dict(center=mark['center'] if accepted else None,power=float(model.POWERS[idx]),
                local=local,n=len(samples),area=area)


def run(batch,role,condition,switched):
    history = []
    rows = []
    for i,d in enumerate(batch):
        if role=='restart' and switched and i in (8,16):
            history.clear()
        c = scene.SCENES[(condition+int(switched and 8<=i<16))%3]
        for j,r in enumerate(d['records']):
            bank = r['cameras'][c]
            primary = bank['genuine']
            x = primary['context']
            main = measure(x,history,role)
            if role=='reset':
                assert (main['center'] is not None)==scene.accepts(primary['online'])
            valid = bool(main['center'] and r['truth'] and np.linalg.norm(
                np.subtract(main['center'],r['truth']))<=.5*x['key'][3])
            available = not r['removed'] and primary['raw'] is None
            hits = [k for k,v in bank.items() if k!='genuine' and measure(
                           v['context'],history,role)['center'] is not None]
            negative = [k for k in hits if bank[k]['raw'] is None and not r['removed']]
            rows.append(dict(scene=c,start=condition,seed=d['seed'],i=i,frame=j,eligible=available,
                accepted=main['center'] is not None,correct=valid,hits=hits,negative=negative,**main))
        if role!='freeze' or i<8:
            history.append(dict(key=x['key'],**x['post']))
    return rows


def count(rows):
    eligible = [r for r in rows if r['eligible']]
    saved = [r for r in eligible if r['correct']]
    return dict(n=len(eligible),correct=len(saved),wrong=sum(r['accepted'] for r in eligible)-len(saved),
                negative=sum(len(r['negative']) for r in rows),empty=sum('empty' in r['hits'] for r in rows),
                all_negative=sum(len(r['hits']) for r in rows),accepted=sum(r['accepted'] for r in rows),
                nonlocal_area=sum(not r['local'] for r in saved))


def panel(batch,switched):
    stats = {}
    groups = ('initial','middle','final','held')
    names = [0,8,16,24,28]
    for role in ROLES:
        rows = [x for condition in range(3) for x in run(batch,role,condition,switched)]
        d = stats[role] = {k:count([r for r in rows if a<=r['i']<b])
                      for k,a,b in zip(groups,names[:-1],names[1:],strict=True)}
        d['all'] = count([r for r in rows if r['i']<24])
        if role=='reset':
            reference = rows
        events = []
        new_errors = 0
        for r,v in zip(rows,reference,strict=True):
            assert (r['seed'],r['frame'],r['scene'],r['eligible'])==(v['seed'],v['frame'],v['scene'],v['eligible'])
            new_errors += len(set(r['negative'])-set(v['negative']))
            new_errors += int(r['eligible'] and r['accepted'] and not r['correct']
                              and (not v['accepted'] or v['correct']))
            if (r['eligible'] and (r['accepted'],r['correct'])!=(v['accepted'],v['correct'])) or r['negative']!=v['negative']:
                events.append(dict(r,prior=v['accepted'],prior_correct=v['correct'],prior_negative=v['negative']))
        d['changes'] = events
        d['new_errors'] = new_errors
        d['passive'] = (not new_errors and d['final']['correct']>=stats['reset']['final']['correct']+2 and
            all(d[k][q]<=stats['reset'][k][q] for k in groups for q in ('negative','wrong'))
            and not d['held']['accepted'] and not d['held']['all_negative'] and not d['all']['empty'])
    return stats


def main():
    files = [Path(__file__),Path(scene.__file__),Path(model.__file__),Path(rule.__file__)]
    start = process_time()
    batch = []
    total = 0.
    for i in range(28):
        p,q = ROOT/f'trial-{i}.json',ROOT/f'audit-{i}.json'
        files.extend((p,q))
        d = json.loads(p.read_bytes())
        assert d['i']==i and d['seed']==178401+i
        for pins in (d['pins'],json.loads(q.read_bytes())):
            assert all(scene.digest(k)==v for k,v in pins.items())
        total += d['cpu']
        batch.append(d)
    result = dict(switch=panel(batch,True),constant=panel(batch,False))
    for table in result.values():
        for role,y in table.items():
            print(role,*(tuple(y[k][q] for q in ('correct','negative')) for k in ('initial','middle','final')),
                  y['held']['accepted'],y['passive'])
    result.update(cpu=total+process_time()-start,pins=scene.pins(files))
    with (ROOT/'results.json').open('x') as f:
        f.write(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
