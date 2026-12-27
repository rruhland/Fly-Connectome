"""CL1805. Test observed transverse motion on the gripper camera."""
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import new_desk_score as prior, side_realism as util

ROOT = Path('artifacts/cl1805_gripper_line')
ROLES = ('vertical','local','past','carry','restart','shift')


def pause(series):
    marks = [x['genuine']['mark'] for x in series[:6] if x['genuine']['mark']]
    if len(marks)>=4:
        return np.median(marks,axis=0)


def features(held):
    return np.array([1.,(held[0]-240.)/48.,(held[1]-240.)/80.])


def lesson(held,frames):
    terms = []
    if held is not None:
        for x in frames:
            if not x['mark']:
                continue
            dx,dy = np.subtract(x['mark'][:2],held[:2])/held[2]
            if 1.2<dy<14. and abs(dx)<.55*dy:
                terms.append([float(dx*dy),float(dy*dy)])
    if terms:
        return tuple(np.sum(terms,axis=0))
    return 0.,0.


def prior_slope(held,bank,role):
    if role in ('local','vertical') or not bank:
        return 0.
    a,y = map(np.asarray,zip(*bank))
    if role=='shift':
        y = np.roll(y,len(y)//2)
    return float(features(held)@np.linalg.solve(a.T@a+.35*np.eye(3),a.T@y))


def line(held,earlier,bank,role):
    if held is None:
        return
    start = prior_slope(held,bank,role)
    if role in ('vertical','past'):
        return start
    x,y = lesson(held,earlier)
    return (x+4.*start)/(y+4.)


def check(item,history,held,slope,read):
    valid = [r for r in history if r['mark']]
    now,t = item['mark'],item['stamp']
    if held is None or now is None or len(valid)<2 or not 0<=read-t<=.068:
        return
    a,b = valid[-2:]
    if not (.012<b['stamp']-a['stamp']<=.085 and .012<t-b['stamp']<=.085):
        return
    r = held[2]
    if min(b['mark'][1]-a['mark'][1],now[1]-b['mark'][1])<.4*r:
        return
    x,y = np.subtract(now[:2],held[:2])/r
    return dict(error=float(abs(x-y*slope)),spread=(item['extent'] or 0.)/r)


def accept(result,streak):
    return bool(result and result['error']<=.65 and (not streak or result['spread']>=1.1))


def replay(panel,cases,history,role,streak):
    rows,bank = [],[]
    for i,(r,d) in enumerate(zip(panel,cases,strict=True)):
        if role=='restart' and not r['k']:
            bank.clear()
        assert r['fall']['seed']==d['seed']
        series = d['series']
        hold = pause(series)
        for j in (0,1):
            side = history[2*i+j]
            frames = series[j-2]
            assert r['fall']['seed']==side['seed'] and side['j']==j
            prev = [z['genuine'] for z in series[:j-2]]
            slope = line(hold,prev,bank,role)
            genuine = r['targets'][j]['genuine']
            read = genuine['label']['read']
            values = {k:check(f,prev,hold,slope,read) for k,f in frames.items()}
            yes = {k:accept(v,streak) for k,v in values.items()}
            ok = yes['genuine']
            gain = side['correct'] and not side['reset']
            joint = [k for k in side['false'] if yes[k]]
            raw = [k for k in side['raw_hits'] if yes[k]]
            rows.append(dict(seed=d['seed'],seq=r['seq'],g=r['g'],j=j,held=side['held'],gain=gain,
                eligible=side['eligible'],proposed=side['correct'],early=side['lead']>0,
                match=ok,used=side['accepted'] and ok,correct=side['correct'] and ok,
                wrong=side['wrong'] and ok,raw_match=side['raw_correct'] and ok,coherent=joint,
                raw_coherent=raw,isolated=side['false'] if ok else [],n=len(bank),slope=slope,
                error=values['genuine'] and values['genuine']['error']))
        x,y = lesson(hold,[z['genuine'] for z in series])
        if y:
            bank.append((features(hold),x/y))
    return rows


def summarize(rows):
    held = [r for r in rows if r['held']]
    shots = [r for r in rows if not r['held']]
    useful = [r for r in shots if r['correct']]
    def n(key):
        return sum(len(r[key]) for r in shots)
    out = dict(count=len(useful),early=sum(r['early'] for r in useful),gains=sum(r['gain'] for r in useful),
               negative=n('coherent'),isolated=n('isolated'),wrong=sum(r['wrong'] for r in shots),
               raw=sum(r['raw_match'] for r in shots),raw_false=n('raw_coherent'),
               waits=sum(r['match'] for r in held),blocks=[sum(r['g']==g for r in useful) for g in range(3)],
               kept=[[r['seed'],r['j']] for r in useful])
    out['clears'] = (out['count']>=8 and out['early']>=2 and out['gains']>=2 and
                     not any(out[k] for k in ('negative','wrong','waits')))
    return out


def main():
    start = process_time()
    source = prior.ROOT/'results.json.gz'
    base = json.loads(gzip.decompress(source.read_bytes()))
    files = [Path(__file__),source,Path(prior.__file__)]
    hist = base['rows']['retrieve']
    for a,b in zip(hist,base['rows']['reset'],strict=True):
        a.update(reset=b['correct'],raw_correct=a['raw_error'] is not None and a['raw_error']<=.5)
    total = 0.
    data = {role+('-streak' if flag else ''):[] for role in ROLES for flag in (False,True)}
    for i in range(8):
        src = ROOT/f'images-{i}.json.gz'
        files.append(src)
        d = json.loads(gzip.decompress(src.read_bytes()))
        assert all(util.digest(k)==v for k,v in d['pins'].items())
        total += d['cpu']
        panel = prior.read(i)['rows']
        for role in ROLES:
            for flag in (False,True):
                data[role+('-streak' if flag else '')].extend(replay(panel,d['rows'],hist[30*i:30*i+30],role,flag))
    stats = {k:summarize(v) for k,v in data.items()}
    for k,v in stats.items():
        print(k,v['count'],v['early'],v['gains'],v['negative'],v['isolated'],v['raw'],v['raw_false'])
    out = dict(stats=stats,data=data,pins=util.pins(files),cpu=total+process_time()-start)
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
