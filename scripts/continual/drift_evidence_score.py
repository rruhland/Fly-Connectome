"""CL1695. Check available public optical directions, with a separate crossing grader."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from resource import RUSAGE_CHILDREN, getrusage
from statistics import mean, median
import subprocess
import time

from . import desk_landmarks as lens, desk_rise as obs, drift_evidence as model, grant_clock

ROOT = Path('artifacts/cl1695_drift_evidence')
PLAN = ROOT/'PROTOCOL.md'
LOCK = '5cac1c539ce317f68c0b1499bc725ab114e0cad5820a4377815adb84ec1c6d4a'
PANELS = {'switch': 'cl1652_gap_transfer/carry-', 'gentle': 'cl1668_gentle_return/flex-',
          'signed': 'cl1693_response_trial/signed-'}
AXES = ROOT.parent/'cl1694_landing_access/axes.json'
CONTROLS = ('fall','raw','mean','zero')


def digest(b):
    return sha256(b).hexdigest()


def desk(pins):
    raw = subprocess.check_output(['git','show',lens.DESK])
    pins[lens.DESK] = digest(raw)
    groups = {}
    for r in csv.DictReader(raw.decode().splitlines()):
        groups.setdefault(int(r['id']), []).append(r)
    assert list(groups) == list(range(51,59))
    for i, rows in groups.items():
        frames = [obs.mark(j,r) for j,r in enumerate(rows)]
        x = [float(r['dx_r']) if f.gap is not None else None
             for f,r in zip(frames,rows,strict=True)]
        yield i, model.Series(frames,x)


def simulation(detections):
    marks = lens.sim_marks(detections)
    if not marks:
        return model.Series([],[])
    held = []
    for d in detections:
        if d['gate']['verified'] or len(held) == 5:
            break
        if d['face'] and d['ball']:
            held.append(d['ball'][2])
        else:
            held.clear()
    assert len(held) == 5
    radius = median(held)
    frames, ball = [], []
    for i,(m,d) in enumerate(zip(marks,detections[-len(marks):],strict=True)):
        xy = d['ball'] if m.gap is not None else None
        if xy:
            assert m.dx == (xy[0]-d['face'][0])/radius
        accepted = bool(xy and .65 < xy[2]/radius < 1.45)
        frames.append(obs.Frame(i,m.frame,m.read,m.gap,accepted,False))
        ball.append(xy[0]/radius if xy else None)
    return model.Series(frames,[m.dx for m in marks],ball)


def simulate_file(path,pins):
    raw = path.read_bytes()
    pins[str(path)] = digest(raw)
    data = [r for r in json.loads(gzip.decompress(raw)) if r['level'] is not None]
    assert len(data) == 6
    for r in data:
        yield r['seed'], simulation(r['detections'])


def run_group(group, cases):
    memories = [model.Adapt(), model.Adapt()]
    for j,(key,series) in enumerate(cases):
        yield dict(id=key, group=group, order=j, activated=bool(series.frames),
                   **model.stream(series,memories))


def scored(rows, stage):
    for r in rows:
        c, y = r[stage], r['target']
        if c and y and y['second'] > c['read']:
            yield dict(key=r['id'], group=r['group'], later=r['order']>0,
                       drift=y['drift'], lead=y['second']-c['read'],
                       aligned=y['first']==c['low'], **c)


def stats(rows):
    if not rows:
        return dict(n=0)
    clear = [r for r in rows if abs(r['drift'])>1.]
    def match(r,k):
        return r['forecasts'][k]*r['drift'] > 0
    def stable_counts(z):
        v = [r for r in z if r['stable']]
        return dict(total=len(z), calls=len(v), wrong=sum(not match(r,'fall') for r in v),
                    timely=[sum(r['lead']>=100+d for r in v) for d in (40,86.64)],
                    timelyRight=[sum(r['lead']>=100+d and match(r,'fall') for r in v) for d in (40,86.64)])
    out = dict(n=len(rows), memories=sum(r['n']>0 for r in rows), clear=len(clear),
               right=sum(r['drift']>0 for r in rows),
               aligned=sum(r['aligned'] for r in rows), stable=stable_counts(rows),
               clearStable=stable_counts(clear),
               timely=[sum(r['lead']>=100+d for r in rows) for d in (40,86.64)],
               mae={}, signs={}, clearSigns={})
    for k in rows[0]['forecasts']:
        out['mae'][k] = mean(abs(r['drift']-r['forecasts'][k]) for r in rows)
        out['signs'][k] = sum(match(r,k) for r in rows)
        out['clearSigns'][k] = sum(match(r,k) for r in clear)
    if 'ball' in rows[0]:
        out['ablation'] = {k:dict(right=sum(r[k]*r['drift']>0 for r in rows),
            clearRight=sum(r[k]*r['drift']>0 for r in clear),
            disagreement=sum(r[k]*r['forecasts']['raw']<=0 for r in rows))
            for k in ('ball','blade')}
    return out


def summarize(rows,stage,real=False):
    data = list(scored(rows,stage))
    later = [r for r in data if r['later']]
    key = 'key' if real else 'group'
    omitted = {i: stats([r for r in later if r[key]!=i]) for i in sorted({r[key] for r in later})}
    s = stats(later)
    passed = bool(later and s['mae']['adapt'] <= .9*min(s['mae'][k] for k in CONTROLS)
                  and s['clearSigns']['adapt'] >= s['clearSigns']['fall'])
    return dict(offers=len(rows), activated=sum(r['activated'] for r in rows),
                available=sum(r[stage] is not None for r in rows),
                targets=sum(r['target'] is not None for r in rows),
                retained=sum(r['accepted'] is not None for r in rows),
                all=stats(data), first=stats([r for r in data if not r['later']]), later=s,
                omitted=omitted, passed=passed)


def crossings(rows,axes,stage):
    # Only after predictions on all histories. Each comparison is on available cues.
    result = []
    for r,m in zip(rows,axes,strict=True):
        assert r['id']==m['seed']
        events = m['events']
        a, b = events[:2]
        assert a[2]>0 and b[2]>0
        miss = events[1+m['start']['n'][0]]
        c = r[stage]
        out = dict(id=r['id'], lively=m['level']>.7, outside=miss[2]>.076,
                   driftY=1000*(b[6]-a[6]), missY=1000*miss[6], seen=bool(c))
        if c:
            out.update(raw=c['forecasts']['raw'], fall=c['forecasts']['fall'],
                       side=c['xLow']+c['forecasts']['fall'], low=c['xLow'], stable=c['stable'])
        result.append(out)

    def grade(cases):
        seen = [r for r in cases if r['seen']]
        return dict(n=len(cases), seen=len(seen), stable=sum(r['stable'] for r in seen),
                    **{k:sum(r[k]*r[label]>0 for r in seen)
                       for k,label in (('raw','driftY'),('fall','driftY'),('low','missY'),('side','missY'))})
    lively = [r for r in result if r['lively']]
    return dict(all=grade(result), lively=grade(lively), outside=grade([r for r in lively if r['outside']]),
                rows=result)


def main():
    assert digest(PLAN.read_bytes())==LOCK
    files = [Path(__file__), PLAN, AXES, *(Path(m.__file__) for m in (model,obs,lens,grant_clock))]
    pins = {str(f.resolve().relative_to(Path.cwd())): digest(f.read_bytes()) for f in files}
    data = dict(desk=list(run_group(0,desk(pins))))
    for name,prefix in PANELS.items():
        data[name] = [r for g in range(4) for r in
                      run_group(g,simulate_file(ROOT.parent/f'{prefix}{g}.json.gz',pins))]
    summary = {k:{s:summarize(v,s,k=='desk') for s in ('one','two')} for k,v in data.items()}
    axes = json.loads(AXES.read_bytes())['rows']
    grader = {s:crossings(data['signed'],axes,s) for s in ('one','two')}
    c = getrusage(RUSAGE_CHILDREN)
    cpu = time.process_time()+c.ru_utime+c.ru_stime
    for panel,d in summary.items():
        for k,x in d.items():
            print(panel,k,x['available'],x['passed'],x['later']['n'],
                  {m:round(v,3) for m,v in x['later']['mae'].items()},x['all']['stable'])
    print('CPU',cpu)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(pins=pins,rows=data,summary=summary,grader=grader,cpu=cpu),f,allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
