"""CL1664. Does activation timing identify how much of an earlier lift arrives?"""
import argparse
from bisect import bisect_right
import csv
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import subprocess

from . import grant_clock_score as study
from .grant_clock import Position, TICK, times

SOURCE = study.DESK.replace('optical.csv', 'readings.csv')
ROOT = study.ROOT
RESULT = ROOT/'motion.json.gz'
MODES = ('zero','fixed','frozen','carry','prior','all','small','large')


def interpolate(trace, at):
    """No projection outside the recorded interval."""
    t,x = trace
    if not t[0] <= at <= t[-1]:
        return None
    i = bisect_right(t,at)-1
    if at == t[i]:
        return x[i]
    return x[i] + (x[i+1]-x[i]) * ((at-t[i])/(t[i+1]-t[i]))


def measure(trace, at):
    a,b = (interpolate(trace, at+d) for d in (-33.,33.))
    return dict(lift=interpolate(trace,at), speed=None if None in (a,b) else (b-a)/.066)


def history(traces, at):
    values = [measure(t,at) for t in traces]
    def center(k):
        valid = [v[k] for v in values if v[k] is not None]
        return median(valid) if valid else None
    return dict(lift=center('lift'), speed=center('speed'))


def shifts(row, i):
    p = Position(row['stamp'],0.,row['gap'],True)
    assert times(p)[i] == row['forecasts'][i]['frozen']
    return [times(replace(p,gap=p.gap+d))[i] for d in study.SHIFT]


def predict(row, i, lag, prior, recent):
    """Only earlier traces and the activation forecast can enter."""
    v = row['forecasts'][i]
    small,large = shifts(row,i)
    out = dict(zero=dict(lift=0.,speed=0.))
    for k in ('fixed','frozen','carry'):
        out[k] = history(recent,v[k]-lag)
    out['prior'] = history(prior,v['frozen']-lag)
    out['all'] = history(prior+recent,v['frozen']-lag)
    out['small'] = history(recent,small-lag)
    out['large'] = history(recent,large-lag)
    return out


def replay(rows, csvtext):
    traces = {}
    for record in csv.DictReader(csvtext.splitlines()):
        t,x = traces.setdefault(int(record['id']),([],[]))
        t.append(float(record['read_ms']))
        x.append(float(record['lift_mm']))
        assert (t[0]==0 and x[0]==0 and (len(t)==1 or t[-1]>t[-2]))
    assert list(traces)==list(range(41,59))
    prior = list(traces.values())[:10]
    recent = []
    out = []
    for k,row in enumerate(rows,51):
        assert row['seed']==k and len(recent)==k-51
        for i,stamp in enumerate(row['raw']):
            for lag in (10,40,70):
                pred = predict(row,i,lag,prior,recent)
                out.append(dict(seed=k, low=i+1, lag=lag, prediction=pred, at=stamp-lag,
                                observed=measure(traces[k],stamp-lag)))
        recent.append(traces[k])
    return out


def grade(rows, key):
    def positive(v):
        return v>=1. if key=='lift' else v>50.
    def error(seq, k):
        if not seq:
            return dict(n=0)
        actual = [r['observed'][key] for r in seq]
        predicted = [r['prediction'][k][key] for r in seq]
        y = [positive(t) for t in actual]
        x = [positive(t) for t in predicted]
        hits = sum(a and b for a,b in zip(x,y,strict=True))
        return dict(n=len(seq),mae=mean(abs(a-b) for a,b in zip(predicted,actual,strict=True)),
                    positive=sum(y), true=hits, false=sum(x)-hits, missed=sum(y)-hits)
    ok = [r for r in rows if r['observed'][key] is not None]
    def has(r,k):
        return r['prediction'][k][key] is not None
    def matched(modes):
        seq = [r for r in ok if all(has(r,k) for k in modes)]
        return {k:error(seq,k) for k in modes}
    return dict(available=len(ok), all={k:error([r for r in ok if has(r,k)],k) for k in MODES},
                matched=matched(MODES[:-2]), stress=matched(('frozen','small','large')))


def sim_rows(rows, paths):
    for name,prefix in study.SIM.items():
        cases = {}
        for g in range(4):
            path = ROOT.parent/f'{prefix}{g}.json.gz'
            paths.append(path)
            for r in json.loads(gzip.decompress(path.read_bytes())):
                if r['level'] is not None:
                    cases[r['seed']] = r
        for a in rows[name]:
            if 'forecasts' not in a:
                continue
            r = cases[a['seed']]
            t = next(t for t in r['trace'] if t['choice'])
            start = t['obs']['now']
            assert r['trace'][0]['obs']['now']==-.5 and t['effect']['n']==0
            player = (t['effect']['request']['time']-.5-start)*1000
            p = {k:a['forecasts'][0][k]-40 for k in ('fixed','frozen','carry','mean','wrong')}
            small,large = shifts(a,0)
            p.update(small=small-40,large=large-40,player=player)
            time = (r['contacts'][0]['time']-start)*1000 if r['contacts'] else None
            deadline = next((t['obs']['now'] for t in r['trace'] if t['stopped']),None)
            stop = None if deadline is None else (deadline-start)*1000
            yield dict(panel=name,seed=a['seed'],time=time,deadline=stop,prediction=p)


def first_contacts(rows):
    seq = [r for r in rows if r['time'] is not None]
    def mode(k):
        errors = [abs(r['prediction'][k]-r['time']) for r in seq]
        return dict(mae=mean(errors),within=sum(e<=TICK for e in errors),
                    past=sum(r['prediction'][k]<=0 for r in seq),
                    late=sum(r['prediction'][k]>r['time']+TICK for r in seq),
                    optimistic=sum(r['time']<TICK<=r['prediction'][k] for r in seq))
    return dict(eligible=len(rows), contacts=len(seq), early=sum(r['time']>=TICK for r in seq),
                expired=sum(r['deadline'] is not None and r['time']>=r['deadline'] for r in seq),
                modes={k:mode(k) for k in seq[0]['prediction']})


def compute():
    paths = [study.ARCHIVE,ROOT/'MOTION.md',Path(__file__),Path(study.__file__),Path(study.clock.__file__)]
    saved = json.loads(gzip.decompress(study.ARCHIVE.read_bytes()))
    assert all(sha256(Path(p).read_bytes()).hexdigest()==v for p,v in saved['pins'].items())
    raw = subprocess.check_output(['git','show',SOURCE])
    desk = replay(saved['rows']['desk'],raw.decode())
    stats = {f'{low}-{lag}':{k:grade([r for r in desk if r['low']==low and r['lag']==lag],k)
                            for k in ('lift','speed')} for low in (1,2) for lag in (10,40,70)}
    rows = list(sim_rows(saved['rows'],paths))
    simulation = {m:first_contacts([r for r in rows if r['panel']==m]) for m in study.SIM}
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in paths}
    return dict(desk=desk, stats=stats, rows=rows, simulation=simulation, pins=pins,
                public={SOURCE:sha256(raw).hexdigest()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true')
    args = parser.parse_args()
    data = compute()
    cpu = study.view.cpu.cpu()
    if args.record:
        with RESULT.open('xb') as f:
            f.write(gzip.compress(json.dumps(dict(data,cpu=cpu),allow_nan=False,
                                             separators=(',',':')).encode(),mtime=0))
    else:
        saved = json.loads(gzip.decompress(RESULT.read_bytes()))
        del saved['cpu']
        assert data == saved
    for key,z in data['stats'].items():
        print(key,z['lift']['matched']['frozen'],z['speed']['matched']['frozen'])
    print('CPU',cpu)


if __name__=='__main__':
    main()
