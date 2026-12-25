"""CL1103. A causal second-difference memory across table and desk cameras."""
import csv
from hashlib import sha256
import gzip
import io
import json
from pathlib import Path
from statistics import median,mean
import subprocess
from time import process_time

from . import desk_landmarks as lens

ROOT = Path('artifacts/cl1103_gap_bridge')
TABLE = ROOT.parent/'cl909_intercept_games/carry/live-3.json.gz'
RADIUS = .020
GRAVITY = -9.81/RADIUS
ROLES = ('carry','frozen','cold','velocity','gravity','local','reversed','earth')


def fit(a,b,c):
    t,x = a
    u,y = b
    v,z = c
    assert t<u<v
    return 2*((z-y)/(v-u)-(y-x)/(u-t))/(v-t)


def table(games):
    for g in games:
        for p in g['points']:
            obs = p['obs']
            for i,o in enumerate(obs):
                x = o[1]
                if x is None or x[4]<=.85 or x[1]<0 or i<2 or i+4>=len(obs):
                    continue
                a = obs[i-1][1]
                if not a or a[4]<=.85 or a[1]>=0:
                    continue
                chord = [(t/60,obs[t][1][2]/RADIUS) for t in (i-2,i,i+4)
                         if obs[t][1] and obs[t][1][4]>.85]
                if len(chord)==3:
                    yield fit(*chord)


def desk(raw):
    result = {i:[] for i in range(51,59)}
    for r in csv.DictReader(io.StringIO(raw.decode())):
        result[int(r['id'])].append((float(r['read_ms']),float(r['frame_ms'])/1000,
                                     float(r['gap_r']) if r['gap_r'] else None))
    return result


def simulated(r):
    held = []
    for d in r['detections']:
        if d['gate']['verified']:
            start = d['gate']['read']
            break
        if len(held)<5:
            if d['face'] and d['ball']:
                held.append(d['ball'][2])
            else:
                held.clear()
    else:
        return []
    assert len(held)==5
    return [(1000*(d['gate']['read']-start),d['gate']['stamp']-start,
             (d['face'][1]-d['ball'][1])/median(held) if d['face'] and d['ball'] else None)
            for d in r['detections']]


def forecast(prefix,prior,lessons):
    assert all(t<=0 for t,_,_ in prefix)
    past = [(t,y) for _,t,y in prefix if y is not None]
    if len(past)<2 or prefix[-1][2] is None or prefix[-1][0]!=0:
        return None
    (a,x),(b,y) = past[-2:]
    assert b>a
    def update(initial):
        return (initial+sum(lessons))/(1+len(lessons))
    accel = dict(carry=update(prior),frozen=prior,cold=mean(lessons) if lessons else 0.,
                 velocity=0.,gravity=GRAVITY,local=fit(*past[-3:]) if len(past)>=3 else None,
                 reversed=update(-prior),earth=update(GRAVITY))
    return dict(points=past[-2:],gap=y,speed=(y-x)/(b-a),accel=accel,n=len(lessons))


def score(history,prior):
    lessons,rows = [],[]
    for seed,marks in history.items():
        row = dict(seed=seed,activated=bool(marks))
        rows.append(row)
        if not marks:
            continue
        assert all(a[0]<=b[0] and a[1]<b[1] for a,b in zip(marks,marks[1:]))
        pred = forecast([p for p in marks if p[0]<=0],prior,lessons)
        if not pred:
            continue
        row['issued'] = pred
        later = [p for p in marks if p[0]>0]
        if len(later)<2 or later[1][2] is None:
            continue
        _,t,value = later[1]
        (a,_),(b,y) = pred['points']
        expected = {k:y+pred['speed']*(t-b)+.5*w*(t-a)*(t-b)
                    for k,w in pred['accel'].items() if w is not None}
        lesson = fit(*pred['points'],(t,value))
        row.update(target=value,lesson=lesson,horizon_ms=1000*(t-b),lead_ms=t*1000,
                   errors={k:x-value for k,x in expected.items()})
        lessons.append(lesson)
    return rows


def report(rows):
    def stats(seq,k):
        errors = [r['errors'][k] for r in seq if k in r.get('errors',{})]
        return dict(n=len(errors),mae=mean(map(abs,errors)),bias=mean(errors),
                    worst=max(map(abs,errors))) if errors else dict(n=0)
    usable = [r for r in rows if 'errors' in r]
    first = [r for r in usable if not r['issued']['n']]
    later = [r for r in usable if r['issued']['n']]
    checks = {}
    for k in ('cold','frozen','earth'):
        diff = [abs(r['errors'][k])-abs(r['errors']['carry']) for r in later]
        if diff:
            checks[k] = dict(omit=sum(diff)-max(diff),passed=sum(diff)>max(diff)
                             and stats(later,'carry')['mae']<=.9*stats(later,k)['mae'])
    return dict(total=len(rows),activated=sum(r['activated'] for r in rows),
                issued=sum('issued' in r for r in rows),checks=checks,
                horizon=median(r['horizon_ms'] for r in usable),lead=median(r['lead_ms'] for r in usable),
                **{part:{k:stats(seq,k) for k in ROLES} for part,seq in
                   [('first',first),('later',later),('all',usable)]})


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',TABLE,Path(lens.__file__)}
    sample = list(table(json.loads(gzip.decompress(TABLE.read_bytes()))['games']))
    prior = median(sample)
    raw = subprocess.check_output(['git','show',lens.DESK])
    rows = {'desk':score(desk(raw),prior)}
    for n in (1094,1096):
        rows[n] = []
        for i in range(4):
            f = next(ROOT.parent.glob(f'cl{n}_*/part-{i}.json.gz'))
            files.add(f)
            runs = json.loads(gzip.decompress(f.read_bytes()))
            seq = {r['seed']:simulated(r) for r in runs if r['role']=='carry' and r['level'] is not None}
            assert len(seq)==8
            rows[n].extend(score(seq,prior))
    stats = {k:report(v) for k,v in rows.items()}
    d = dict(rows=rows,stats=stats,desk=lens.DESK,digest=sha256(raw).hexdigest(),chords=sample,prior=prior,
             cpu=process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(len(sample),prior,d['cpu'])
    for k,z in stats.items():
        print(k,z['all']['carry']['n'],[(r,round(z['later'][r]['mae'],3)) for r in ROLES])


if __name__=='__main__':
    main()
